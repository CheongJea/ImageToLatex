"""
download_models.py

Download the pretrained weights used by ImageToLatex into the models/ folder:
    models/unimernet_base/          UniMERNet Base (formula recognition, ~1.3 GB)
    models/mfd_yolo/yolo_v8_ft.pt   PDF-Extract-Kit MFD YOLOv8 (formula detection, ~334 MB)

Files that already exist with a plausible size are skipped, so the script can be
run again safely (e.g. after an interrupted download).

Run from the repository root:
    python scripts/download_models.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

# Make the imagetolatex package importable when the script is run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imagetolatex import config  # noqa: E402

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("Error: huggingface_hub is not installed. Install the requirements first.")
    sys.exit(1)

# Hugging Face repositories of the two models
UNIMERNET_REPOSITORY = "wanderkid/unimernet_base"
YOLO_REPOSITORY = "opendatalab/pdf-extract-kit-1.0"
YOLO_FILE_IN_REPOSITORY = "models/MFD/YOLO/yolo_v8_ft.pt"

# A downloaded file smaller than this is an error page, not a model
MINIMUM_WEIGHT_BYTES = 100 * 1024 * 1024


def is_valid_weight_file(file_path):
    """True when the file exists and is large enough to be a real checkpoint."""
    return file_path.is_file() and file_path.stat().st_size >= MINIMUM_WEIGHT_BYTES


def download_unimernet():
    """Download the UniMERNet Base folder (config, tokenizer, checkpoint)."""
    checkpoint_path = config.UNIMERNET_MODEL_DIR / config.UNIMERNET_CHECKPOINT_NAME
    if is_valid_weight_file(checkpoint_path):
        print(f"[skip] UniMERNet already present: {checkpoint_path}")
        return True

    print(f"[download] {UNIMERNET_REPOSITORY} -> {config.UNIMERNET_MODEL_DIR}")
    snapshot_download(repo_id=UNIMERNET_REPOSITORY, local_dir=str(config.UNIMERNET_MODEL_DIR))
    return is_valid_weight_file(checkpoint_path)


def download_yolo():
    """Download only the YOLO detection weights and place them under models/mfd_yolo/."""
    if is_valid_weight_file(config.YOLO_WEIGHTS_PATH):
        print(f"[skip] YOLO weights already present: {config.YOLO_WEIGHTS_PATH}")
        return True

    print(f"[download] {YOLO_REPOSITORY}/{YOLO_FILE_IN_REPOSITORY} -> {config.YOLO_WEIGHTS_PATH}")
    with tempfile.TemporaryDirectory() as temporary_folder:
        snapshot_download(repo_id=YOLO_REPOSITORY, local_dir=temporary_folder,
                          allow_patterns=[YOLO_FILE_IN_REPOSITORY])
        downloaded_path = Path(temporary_folder) / YOLO_FILE_IN_REPOSITORY
        if not downloaded_path.is_file():
            return False
        config.YOLO_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(downloaded_path), config.YOLO_WEIGHTS_PATH)
    return is_valid_weight_file(config.YOLO_WEIGHTS_PATH)


def main():
    """Download both models (skipping files that already exist) and print a summary."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Download both models; network errors are reported instead of crashing
    results = {}
    for model_name, download_function in (("UniMERNet", download_unimernet), ("YOLO", download_yolo)):
        try:
            results[model_name] = download_function()
        except Exception as download_error:  # network, permission or disk errors
            print(f"Error while downloading {model_name}: {download_error}")
            results[model_name] = False

    # Summary with file sizes
    print("\nSummary:")
    for model_name, weight_path in (("UniMERNet", config.UNIMERNET_MODEL_DIR / config.UNIMERNET_CHECKPOINT_NAME),
                                    ("YOLO", config.YOLO_WEIGHTS_PATH)):
        size_text = f"{weight_path.stat().st_size / 1024 ** 2:.0f} MB" if weight_path.is_file() else "missing"
        print(f"  {'OK  ' if results[model_name] else 'FAIL'} {model_name:9s} {weight_path} ({size_text})")

    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
