import sys
import json
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent / "ECCV2022-RIFE"))

import torch
import torch.nn.functional as F
from train_log.RIFE_HDv3 import Model

TEST_DIR = Path("dataset/test")
OUTPUT_DIR = Path("submission")

device = "cuda" if torch.cuda.is_available() else "cpu"

CAMERAS = ["front", "left_fwd", "left_bwd", "right_fwd", "right_bwd", "rear"]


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


def project_points(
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
    valid_depth = z > 0.1
    
    xyz_valid = xyz_cam[valid_depth]
    z_valid = xyz_valid[:, 2:3]
    
    uv_hom = (xyz_valid @ K.T) / z_valid
    u = uv_hom[:, 0]
    v = uv_hom[:, 1]
    
    in_frame = (u >= 0) & (u < img_width) & (v >= 0) & (v < img_height)
    
    final_mask = valid_depth.copy()
    valid_indices = np.where(valid_depth)[0][in_frame]
    final_mask2 = np.zeros_like(final_mask, dtype=bool)
    final_mask2[valid_indices] = True
    
    return final_mask2, uv_hom[in_frame, :2], z_valid[in_frame, 0]


def sample_color(img: np.ndarray, u: float, v: float) -> Optional[np.ndarray]:
    H, W = img.shape[:2]
    u0 = int(np.floor(u))
    v0 = int(np.floor(v))
    u1 = u0 + 1
    v1 = v0 + 1
    
    if u0 < 0 or u1 >= W or v0 < 0 or v1 >= H:
        return None
    
    fu = u - u0
    fv = v - v0
    
    c00 = img[v0, u0].astype(np.float32)
    c10 = img[v0, u1].astype(np.float32)
    c01 = img[v1, u0].astype(np.float32)
    c11 = img[v1, u1].astype(np.float32)
    
    c0 = c00 * (1 - fu) + c10 * fu
    c1 = c01 * (1 - fu) + c11 * fu
    c = c0 * (1 - fv) + c1 * fv
    
    return c


def render_lidar_based(
    sample_dir: Path,
    meta: Dict,
    target_camera: str,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    lidar_npz = np.load(sample_dir / "input" / "lidar.npz")
    xyz_world = lidar_npz["xyz"].astype(np.float32)
    
    n_points = len(xyz_world)
    if n_points > 2_000_000:
        stride = n_points // 2_000_000
        xyz_world = xyz_world[::stride]
    
    intrinsics = meta["intrinsics"]
    target_c2w = np.array(meta["poses_c2w"]["target"][target_camera], dtype=np.float32)
    target_intr = intrinsics[target_camera]
    H_target = int(target_intr["height"])
    W_target = int(target_intr["width"])
    K_target = build_K(target_intr)
    
    images = {}
    c2w_all = {}
    K_all = {}
    for cam in CAMERAS:
        for ts in ["t0", "t1"]:
            key = f"{cam}_{ts}"
            img_path = sample_dir / "input" / ts / f"{cam}.jpg"
            images[key] = np.array(Image.open(img_path))
            c2w_all[key] = np.array(meta["poses_c2w"][ts][cam], dtype=np.float32)
            K_all[key] = build_K(intrinsics[cam])
    
    point_colors = np.zeros((len(xyz_world), 3), dtype=np.float32)
    point_weights = np.zeros(len(xyz_world), dtype=np.float32)
    
    for cam in CAMERAS:
        for ts in ["t0", "t1"]:
            key = f"{cam}_{ts}"
            img = images[key]
            c2w = c2w_all[key]
            K = K_all[key]
            intr = intrinsics[cam]
            
            mask, uv, z = project_points(
                xyz_world, c2w, K, int(intr["width"]), int(intr["height"])
            )
            
            if not np.any(mask):
                continue
            
            valid_idx = np.where(mask)[0]
            
            for i, idx in enumerate(valid_idx):
                u, v = uv[i]
                color = sample_color(img, u, v)
                if color is None:
                    continue
                
                depth = z[i]
                weight = 1.0 / (depth + 0.1)
                
                if cam == target_camera:
                    weight *= 10.0
                
                ts_weight = (1 - alpha) if ts == "t0" else alpha
                weight *= ts_weight
                
                point_colors[idx] += color * weight
                point_weights[idx] += weight
    
    has_color = point_weights > 0.01
    colored_idx = np.where(has_color)[0]
    
    if len(colored_idx) == 0:
        return np.zeros((H_target, W_target, 3), dtype=np.float32), np.zeros((H_target, W_target), dtype=np.float32)
    
    xyz_colored = xyz_world[colored_idx]
    colors_colored = point_colors[colored_idx] / point_weights[colored_idx, np.newaxis]
    
    mask_target, uv_target, z_target = project_points(
        xyz_colored, target_c2w, K_target, W_target, H_target
    )
    
    if not np.any(mask_target):
        return np.zeros((H_target, W_target, 3), dtype=np.float32), np.zeros((H_target, W_target), dtype=np.float32)
    
    render_idx = np.where(mask_target)[0]
    
    render_img = np.zeros((H_target, W_target, 3), dtype=np.float32)
    render_weight = np.zeros((H_target, W_target), dtype=np.float32)
    render_depth = np.full((H_target, W_target), 1e10, dtype=np.float32)
    
    for i, orig_idx in enumerate(render_idx):
        u_f, v_f = uv_target[i]
        u = int(np.round(u_f))
        v = int(np.round(v_f))
        
        if u < 0 or u >= W_target or v < 0 or v >= H_target:
            continue
        
        depth = z_target[i]
        color = colors_colored[orig_idx]
        
        weight = 1.0 / (depth + 0.1)
        
        if depth < render_depth[v, u]:
            render_img[v, u] = color
            render_weight[v, u] = weight
            render_depth[v, u] = depth
    
    return render_img, render_weight


def dilate_confidence(weight: np.ndarray, iterations: int = 3) -> np.ndarray:
    kernel = np.ones((3, 3), dtype=np.uint8)
    weight_dilated = weight.copy()
    for _ in range(iterations):
        weight_dilated = cv2.dilate(weight_dilated, kernel)
    return weight_dilated


def inpaint_with_nn(
    img: np.ndarray,
    weight: np.ndarray,
    max_dist: int = 15,
) -> np.ndarray:
    H, W = img.shape[:2]
    
    mask_known = weight > 0.001
    
    if np.all(mask_known):
        return img
    
    dist, labels = cv2.distanceTransformWithLabels(
        (~mask_known).astype(np.uint8),
        cv2.DIST_L2,
        5
    )
    
    result = img.copy()
    
    unknown_y, unknown_x = np.where(dist > 0)
    
    for y, x in zip(unknown_y, unknown_x):
        d = dist[y, x]
        if d > max_dist:
            continue
        
        nearest_label = labels[y, x]
        nearest_y, nearest_x = np.where(labels == nearest_label)
        if len(nearest_y) > 0:
            result[y, x] = img[nearest_y[0], nearest_x[0]]
    
    return result


def render_sample_improved(model, dis, sample_dir: Path) -> np.ndarray:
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
    
    print(f"  Running LiDAR-based view synthesis...")
    lidar_img, lidar_weight = render_lidar_based(sample_dir, meta, camera, alpha)
    
    H, W = baseline_result.shape[:2]
    
    lidar_weight_dilated = dilate_confidence(lidar_weight, iterations=2)
    
    has_lidar = np.sum(lidar_weight > 0.001)
    total_pixels = H * W
    coverage = has_lidar / total_pixels
    
    print(f"  LiDAR coverage: {coverage*100:.1f}% ({has_lidar}/{total_pixels} pixels)")
    
    if coverage > 0.01:
        inpainted_lidar = inpaint_with_nn(lidar_img, lidar_weight, max_dist=12)
        
        blend_weight = np.clip(lidar_weight_dilated / np.maximum(lidar_weight_dilated.max(), 1e-6), 0.0, 1.0)
        blend_weight = np.minimum(blend_weight * 1.5, 1.0)
        
        lidar_blend = 0.4
        final_weight = blend_weight * lidar_blend
        final_weight_3d = final_weight[:, :, np.newaxis]
        
        result = (
            baseline_result * (1 - final_weight_3d) + 
            inpainted_lidar.clip(0, 255) * final_weight_3d
        ).clip(0, 255)
        
        return result.astype(np.uint8)
    else:
        return baseline_result.astype(np.uint8)


def process_sample(model, dis, sample_dir: Path) -> None:
    pred = render_sample_improved(model, dis, sample_dir)
    out_dir = OUTPUT_DIR / sample_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred).save(out_dir / "pred.jpg")


def main() -> None:
    model = load_rife()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    samples = sorted(p for p in TEST_DIR.iterdir() if p.is_dir())[:1]
    for i, sample_dir in enumerate(samples):
        print(f"[{i + 1}/{len(samples)}] {sample_dir.name}")
        process_sample(model, dis, sample_dir)
    print(f"Done. Results in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
