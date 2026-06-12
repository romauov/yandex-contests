from huggingface_hub import snapshot_download

REPO_ID = "facebook/nllb-200-distilled-600M"
LOCAL_DIR = "weights"


def main() -> None:
    path = snapshot_download(repo_id=REPO_ID, local_dir=LOCAL_DIR)
    print(f"weights downloaded to: {path}")


if __name__ == "__main__":
    main()
