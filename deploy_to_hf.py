"""Deploy Sage-T2I to Hugging Face — Model Hub + Gradio Space.

Usage:
    python deploy_to_hf.py                    # prompt for token
    HF_TOKEN=hf_xxx python deploy_to_hf.py    # token in env
"""
import os, sys
from pathlib import Path
from huggingface_hub import HfApi, login, create_repo, upload_folder, upload_file

REPO_ID = "itriedcoding/sage-t2i"
PROJECT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))

IGNORE = [
    "*.pyc", "__pycache__/*", ".git/*", ".env",
    "training_data/*", "training_log.txt", "train.pid",
    "download_stl10.py", "run_training.bat", "launch_training.vbs",
    "training/*", "checkpoints/*", ".space",
    "deploy_to_hf.py", "predict.py", "cog.yaml",
    ".cogignore", ".github/*",
]

def verify_checkpoint():
    import torch
    ckpt_path = PROJECT_DIR / "checkpoints" / "dit_best.pt"
    if not ckpt_path.exists():
        print(f"[FAIL] Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    ckpt_size = ckpt_path.stat().st_size
    if ckpt_size < 1_000_000:
        print(f"[FAIL] Checkpoint too small ({ckpt_size} bytes) — likely a mock")
        sys.exit(1)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict) or len(sd) < 100:
        n = len(sd) if isinstance(sd, dict) else 0
        print(f"[FAIL] Checkpoint has only {n} tensors — not a real model")
        sys.exit(1)
    print(f"[OK] Checkpoint: {ckpt_path.name} ({ckpt_size/1e6:.1f} MB, {len(sd)} tensors)")
    del sd
    return True

def deploy_model(api):
    print("\n=== Model Hub ===")
    create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    print(f"[OK] https://huggingface.co/{REPO_ID}")
    upload_folder(folder_path=str(PROJECT_DIR), repo_id=REPO_ID, repo_type="model", ignore_patterns=IGNORE)
    print("[OK] Model code uploaded")
    upload_file(
        path_or_fileobj=str(PROJECT_DIR / "checkpoints" / "dit_best.pt"),
        path_in_repo="checkpoints/dit_best.pt",
        repo_id=REPO_ID, repo_type="model",
    )
    print("[OK] dit_best.pt uploaded")
    return f"https://huggingface.co/{REPO_ID}"

def deploy_space(api):
    print("\n=== Gradio Space ===")
    try:
        api.repo_info(repo_id=REPO_ID, repo_type="space")
        print("[OK] Space already exists, updating...")
    except Exception:
        print("[OK] Creating new Space...")
        create_repo(repo_id=REPO_ID, repo_type="space", private=False,
                    space_sdk="gradio", space_sdk_version="6.16.0",
                    space_hardware="cpu-basic")
        print("[OK] Space created")

    upload_folder(folder_path=str(PROJECT_DIR), repo_id=REPO_ID, repo_type="space", ignore_patterns=IGNORE)
    print("[OK] Space code uploaded (checkpoint not uploaded — app downloads from Model Hub at startup)")
    return f"https://huggingface.co/spaces/{REPO_ID}"

def deploy(token, deploy_model_hub=True, deploy_space_demo=True):
    login(token)
    api = HfApi()

    print("=" * 50)
    print(f" Sage-T2I Deploy (user: {api.whoami()['name']})")
    print("=" * 50)

    results = {}
    if deploy_model_hub:
        verify_checkpoint()
        results["model"] = deploy_model(api)
    if deploy_space_demo:
        results["space"] = deploy_space(api)

    print("\n" + "=" * 50)
    print(" DEPLOYMENT COMPLETE")
    print("=" * 50)
    for kind, url in results.items():
        print(f"  {kind.upper()}: {url}")
    print()
    return results

if __name__ == "__main__":
    token = os.environ.get("HF_TOKEN")
    if not token:
        import getpass
        token = getpass.getpass("HuggingFace token: ")
    if not token:
        print("No token provided.")
        sys.exit(1)

    dm = "--model-only" in sys.argv or "--space-only" not in sys.argv
    ds = "--space-only" in sys.argv or "--model-only" not in sys.argv
    deploy(token, deploy_model_hub=dm, deploy_space_demo=ds)
