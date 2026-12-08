"""
config.py

Central place for file paths and model settings used by ImageToLatex.
Every other module reads its paths from here, so the weights can be moved
by changing one value (or the IMAGETOLATEX_MODELS_DIR environment variable).
"""
import os
from pathlib import Path

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------
# Root of the repository (the folder that contains the "imagetolatex" package)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder that stores downloaded model weights (not committed to Git).
# Can be overridden with the IMAGETOLATEX_MODELS_DIR environment variable.
MODELS_DIR = Path(os.environ.get("IMAGETOLATEX_MODELS_DIR", PROJECT_ROOT / "models"))

# Default folder for generated files (.tex, .pdf, visualizations)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ------------------------------------------------------------
# Formula recognition model (UniMERNet Base)
# ------------------------------------------------------------
# Folder with config.json, tokenizer files and the checkpoint
UNIMERNET_MODEL_DIR = MODELS_DIR / "unimernet_base"
# Checkpoint file name used by the Hugging Face release
UNIMERNET_CHECKPOINT_NAME = "pytorch_model.pth"
# Input size (height, width) expected by the UniMERNet image processor
UNIMERNET_IMAGE_SIZE = (192, 672)
# Maximum number of generated tokens for one formula
UNIMERNET_MAX_SEQUENCE_LENGTH = 1536

# ------------------------------------------------------------
# Formula detection model (PDF-Extract-Kit MFD, YOLOv8)
# ------------------------------------------------------------
YOLO_WEIGHTS_PATH = MODELS_DIR / "mfd_yolo" / "yolo_v8_ft.pt"
# Inference settings recommended by the PDF-Extract-Kit MFD demo
YOLO_IMAGE_SIZE = 1280
YOLO_CONFIDENCE_THRESHOLD = 0.25
YOLO_IOU_THRESHOLD = 0.45
