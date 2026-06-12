import sys
import json
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, Tuple

sys.path.insert(0, str(Path(__file__).parent / "ECCV2022-RIFE"))

import torch
import torch.nn.functional as F
from train_log.RIFE_HDv3 import Model

TEST_DIR = Path("dataset/test")
OUTPUT_DIR = Path("submission")

device = "cuda" if torch.cuda.is_available() else "cpu"

MAX_LIDAR_POINTS = 600_000


def load_rife():
    m = Model()
    m.load_model("train_log", -1)
    m.eval()
    return m


def infer_rife(model, img0_np: np.ndarray, img1_np: np.ndarray) -> np.ndarray:
    h, w = img0_np.shape[:2]
    ph = ((h - 1) // 64 + 1) * 64
    pw = ((w - 1) // 64 + 1) * 64

    def to_t(x):
        return torch.from_numpy(x).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)

    t0 = F.pad(to_t(img0_np), (0, pw - w, 0, ph - h))
    t1 = F.pad(to_t(img1_np), (0, pw - w, 0, ph - h))
    with torch.no_grad():
        out = model.inference(t0, t1)
    return (out[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def warp(img: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(
        img,
        (xs + dx).astype(np.float32),
        (ys + dy).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def build_K(intrinsics: Dict) -> np.ndarray:
    return np.array([
        [intrinsics["fx"], 0.0, intrinsics["cx"]],
        [0.0, intrinsics["fy"], intrinsics["cy"]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def project_points_vectorized(
    xyz_world: np.ndarray,
    c2w: np.ndarray,
    K: np.ndarray,
    img_width: int,
    img_height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    R = c2w[:3, :3]
    t = c2w[:3, 3]
    
    w2c_R = R.T
    w2c_t = -w2c_R @ t
    
    xyz_cam = xyz_world @ w2c_R.T + w2c_t
    
    z = xyz_cam[:, 2]
    valid = z > 0.1
    
    xyz_valid = xyz_cam[valid]
    z_valid = xyz_valid[:, 2:3]
    
    uv_hom = (xyz_valid @ K.T) / z_valid
    u = uv_hom[:, 0]
    v = uv_hom[:, 1]
    
    in_frame = (u >= 0) & (u < img_width) & (v >= 0) & (v < img_height)
    
    final_indices = np.where(valid)[0][in_frame]
    
    return final_indices, uv_hom[in_frame, :2], z_valid[in_frame, 0]


def sample_colors_vectorized(
    img: np.ndarray,
    uv: np.ndarray,
) -> np.ndarray:
    H, W = img.shape[:2]
    
    u = uv[:, 0]
    v = uv[:, 1]
    
    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    u1 = u0 + 1
    v1 = v0 + 1
    
    fu = (u - u0).astype(np.float32)
    fv = (v - v0).astype(np.float32)
    
    u0 = np.clip(u0, 0, W - 1)
    u1 = np.clip(u1, 0, W - 1)
    v0 = np.clip(v0, 0, H - 1)
    v1 = np.clip(v1, 0, H - 1)
    
    fu = fu[:, np.newaxis]
    fv = fv[:, np.newaxis]
    
    c00 = img[v0, u0].astype(np.float32)
    c10 = img[v0, u1].astype(np.float32)
    c01 = img[v1, u0].astype(np.float32)
    c11 = img[v1, u1].astype(np.float32)
    
    c0 = c00 * (1 - fu) + c10 * fu
    c1 = c01 * (1 - fu) + c11 * fu
    c = c0 * (1 - fv) + c1 * fv
    
    return c


def render_lidar_optimized(
    sample_dir: Path,
    meta: Dict,
    target_camera: str,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    lidar_npz = np.load(sample_dir / "input" / "lidar.npz")
    xyz_world = lidar_npz["xyz"].astype(np.float32)
    
    n_points = len(xyz_world)
    if n_points > MAX_LIDAR_POINTS:
        stride = n_points // MAX_LIDAR_POINTS
        xyz_world = xyz_world[::stride]
    
    intrinsics = meta["intrinsics"]
    target_intr = intrinsics[target_camera]
    H = int(target_intr["height"])
    W = int(target_intr["width"])
    K = build_K(target_intr)
    
    target_c2w = np.array(meta["poses_c2w"]["target"][target_camera], dtype=np.float32)
    t0_c2w = np.array(meta["poses_c2w"]["t0"][target_camera], dtype=np.float32)
    t1_c2w = np.array(meta["poses_c2w"]["t1"][target_camera], dtype=np.float32)
    
    img_t0 = np.array(Image.open(sample_dir / "input" / "t0" / f"{target_camera}.jpg"))
    img_t1 = np.array(Image.open(sample_dir / "input" / "t1" / f"{target_camera}.jpg"))
    
    idx_t0, uv_t0, z_t0 = project_points_vectorized(
        xyz_world, t0_c2w, K, W, H
    )
    
    idx_t1, uv_t1, z_t1 = project_points_vectorized(
        xyz_world, t1_c2w, K, W, H
    )
    
    idx_target, uv_target, z_target = project_points_vectorized(
        xyz_world, target_c2w, K, W, H
    )
    
    set_t0 = set(idx_t0)
    set_t1 = set(idx_t1)
    set_target = set(idx_target)
    
    common_indices = np.array(list(set_t0 & set_t1 & set_target), dtype=np.int32)
    
    if len(common_indices) < 100:
        return np.zeros((H, W, 3), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
    
    idx_map_t0 = {idx: i for i, idx in enumerate(idx_t0)}
    idx_map_t1 = {idx: i for i, idx in enumerate(idx_t1)}
    idx_map_target = {idx: i for i, idx in enumerate(idx_target)}
    
    indices_t0 = np.array([idx_map_t0[idx] for idx in common_indices])
    indices_t1 = np.array([idx_map_t1[idx] for idx in common_indices])
    indices_target = np.array([idx_map_target[idx] for idx in common_indices])
    
    colors_t0 = sample_colors_vectorized(img_t0, uv_t0[indices_t0])
    colors_t1 = sample_colors_vectorized(img_t1, uv_t1[indices_t1])
    
    colors = colors_t0 * (1 - alpha) + colors_t1 * alpha
    z = z_target[indices_target]
    uv_out = uv_target[indices_target]
    
    render_img = np.zeros((H, W, 3), dtype=np.float32)
    render_weight = np.zeros((H, W), dtype=np.float32)
    render_z = np.full((H, W), 1e10, dtype=np.float32)
    
    u_coords = np.clip(np.round(uv_out[:, 0]).astype(np.int32), 0, W - 1)
    v_coords = np.clip(np.round(uv_out[:, 1]).astype(np.int32), 0, H - 1)
    
    sort_order = np.argsort(z)
    
    for i in sort_order:
        u = u_coords[i]
        v = v_coords[i]
        depth = z[i]
        color = colors[i]
        
        if depth < render_z[v, u]:
            render_img[v, u] = color
            render_weight[v, u] = 1.0 / (depth + 0.5)
            render_z[v, u] = depth
    
    return render_img, render_weight


def render_sample(model, dis, sample_dir: Path) -> np.ndarray:
    meta = json.loads((sample_dir / "meta.json").read_text())
    camera = meta["target_camera"]
    ts = meta["timestamps_ns"]
    alpha = float((ts["target"] - ts["t0"]) / (ts["t1"] - ts["t0"]))

    img0 = np.array(Image.open(sample_dir / "input" / "t0" / f"{camera}.jpg"))
    img1 = np.array(Image.open(sample_dir / "input" / "t1" / f"{camera}.jpg"))

    mean = (img0.astype(np.float32) + img1.astype(np.float32)) * 0.5

    gray0 = cv2.cvtColor(img0, cv2.COLOR_RGB2GRAY)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    flow = dis.calc(gray0, gray1, None)
    dx, dy = flow[..., 0], flow[..., 1]
    w0 = warp(img0, -alpha * dx, -alpha * dy)
    w1 = warp(img1, (1 - alpha) * dx, (1 - alpha) * dy)
    dis_warped = (1 - alpha) * w0.astype(np.float32) + alpha * w1.astype(np.float32)
    dis_blend = (0.55 * dis_warped + 0.45 * mean).clip(0, 255)

    rife = infer_rife(model, img0, img1).astype(np.float32)

    baseline_result = (0.60 * dis_blend + 0.40 * rife).clip(0, 255)
    
    print(f"  Running LiDAR synthesis (optimized, max {MAX_LIDAR_POINTS} pts)...")
    lidar_img, lidar_weight = render_lidar_optimized(sample_dir, meta, camera, alpha)
    
    H, W = baseline_result.shape[:2]
    
    has_lidar = np.sum(lidar_weight > 0.001)
    total_pixels = H * W
    coverage = has_lidar / total_pixels
    
    print(f"  LiDAR coverage: {coverage*100:.1f}% ({has_lidar}/{total_pixels})")
    
    if coverage > 0.005:
        kernel = np.ones((5, 5), dtype=np.uint8)
        weight_dilated = cv2.dilate(lidar_weight, kernel, iterations=2)
        
        dist_transform, labels = cv2.distanceTransformWithLabels(
            (lidar_weight <= 0.001).astype(np.uint8),
            cv2.DIST_L2,
            5
        )
        
        inpainted = lidar_img.copy()
        max_inpaint_dist = 15
        
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                rolled = np.roll(lidar_img, (dy, dx), axis=(0, 1))
                rolled_w = np.roll(weight_dilated, (dy, dx), axis=(0, 1))
                mask = (weight_dilated <= 0.001) & (rolled_w > 0.001)
                inpainted[mask] = rolled[mask]
        
        blend_factor = 0.25
        lidar_mask_3d = (weight_dilated > 0.001)[:, :, np.newaxis]
        
        result = np.where(
            lidar_mask_3d,
            (inpainted.clip(0, 255) * blend_factor + baseline_result * (1 - blend_factor)).clip(0, 255),
            baseline_result
        )
        
        return result.astype(np.uint8)
    else:
        return baseline_result.astype(np.uint8)


def process_sample(model, dis, sample_dir: Path) -> None:
    pred = render_sample(model, dis, sample_dir)
    out_dir = OUTPUT_DIR / sample_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred).save(out_dir / "pred.jpg")


def main() -> None:
    model = load_rife()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    samples = sorted(p for p in TEST_DIR.iterdir() if p.is_dir())
    for i, sample_dir in enumerate(samples):
        print(f"[{i + 1}/{len(samples)}] {sample_dir.name}")
        process_sample(model, dis, sample_dir)
    print(f"Done. Results in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
