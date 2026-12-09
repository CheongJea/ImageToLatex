"""
recognizer.py

Formula recognition with UniMERNet: formula image -> LaTeX string.

The FormulaRecognizer class loads the model once and reuses it for every
image, so the slow loading step (several seconds) happens only one time.
Unlike UniMERNet's demo.py, it does not depend on a YAML file or on the
current working directory: all paths come from imagetolatex/config.py.

Quick test (run from the repository root):
    python -m imagetolatex.recognizer examples/example.png
"""
import contextlib
import io
import os
import sys
import time
import warnings
from pathlib import Path

# Stop albumentations (used inside UniMERNet) from checking online for updates
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
from omegaconf import OmegaConf
from PIL import Image, UnidentifiedImageError

from imagetolatex import config

# Hide deprecation warnings raised inside UniMERNet and its pinned transformers
# version (not actionable for users of this program)
warnings.filterwarnings("ignore", category=FutureWarning, module="unimernet")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

try:
    from unimernet.models.unimernet.unimernet import UniMERModel
    from unimernet.processors.formula_processor import FormulaImageEvalProcessor
except ImportError as import_error:
    raise ImportError(
        "UniMERNet is not installed. Install it in the active environment "
        "(pip install -e \".[full]\" inside the UniMERNet repository)."
    ) from import_error


class FormulaRecognizer:
    """Wrap UniMERNet so that it can be loaded once and called many times."""

    def __init__(self, model_dir=config.UNIMERNET_MODEL_DIR,
                 checkpoint_name=config.UNIMERNET_CHECKPOINT_NAME,
                 device=None):
        # Use the GPU when available; otherwise fall back to the CPU
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Check that the weight files exist before the slow model construction
        self.model_dir = Path(model_dir)
        self.checkpoint_path = self.model_dir / checkpoint_name
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"UniMERNet checkpoint not found: {self.checkpoint_path}\n"
                "Download the weights into the models/ folder first."
            )

        # Build the model configuration in code (replaces UniMERNet's configs/demo.yaml)
        model_settings = OmegaConf.create({
            "arch": "unimernet",
            "load_pretrained": True,
            "load_finetuned": False,
            "pretrained": str(self.checkpoint_path),
            "tokenizer_name": "nougat",
            "tokenizer_config": {"path": str(self.model_dir)},
            "model_name": "unimernet",
            "model_config": {
                "model_name": str(self.model_dir),
                "max_seq_len": config.UNIMERNET_MAX_SEQUENCE_LENGTH,
            },
        })

        # Create the network, load the checkpoint, move it to the device,
        # and switch to evaluation mode (disables dropout)
        # (UniMERNet prints debug lines such as "...Model init" while building; hide them)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = UniMERModel.from_config(model_settings).to(self.device)
        self.model.eval()

        # Image preprocessing: crop margins, resize with padding, grayscale, normalize
        self.image_processor = FormulaImageEvalProcessor(image_size=list(config.UNIMERNET_IMAGE_SIZE))

    def _image_to_tensor(self, formula_image):
        """Convert one PIL image into the model's input tensor (1 x H x W)."""
        rgb_image = formula_image.convert("RGB")
        if rgb_image.width == 0 or rgb_image.height == 0:
            raise ValueError("The image is empty (width or height is 0).")
        try:
            return self.image_processor(rgb_image)
        except Exception as processing_error:
            # prepare_input() returns None for unreadable images, which makes
            # the transform fail; report it as a clear input error
            raise ValueError(f"The image could not be preprocessed: {processing_error}") from processing_error

    def recognize_batch(self, formula_images, batch_size=8):
        """Recognize a list of PIL images and return a list of LaTeX strings (same order)."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        latex_results = []
        # Process the images in chunks so that GPU memory stays bounded
        for start_index in range(0, len(formula_images), batch_size):
            image_chunk = formula_images[start_index:start_index + batch_size]
            input_tensor = torch.stack([self._image_to_tensor(image) for image in image_chunk]).to(self.device)
            # Greedy decoding: sampling parameters are unset so that Hugging Face
            # does not warn about temperature/top_p being ignored
            with torch.no_grad():
                model_output = self.model.generate({"image": input_tensor}, temperature=None, top_p=None)
            latex_results.extend(model_output["pred_str"])
        return latex_results

    def recognize(self, formula_image):
        """Recognize one PIL image and return its LaTeX string."""
        return self.recognize_batch([formula_image])[0]


def load_image(image_path):
    """Open an image file, raising a clear error when it is missing or not an image."""
    try:
        return Image.open(image_path)
    except FileNotFoundError as missing_error:
        raise FileNotFoundError(f"Image file not found: {image_path}") from missing_error
    except UnidentifiedImageError as format_error:
        raise ValueError(f"Not a readable image file: {image_path}") from format_error


def main():
    """Command-line quick test: load the model, recognize one image twice, print timings."""
    if len(sys.argv) != 2:
        print("Usage: python -m imagetolatex.recognizer <image_path>")
        sys.exit(1)

    # Load the input image first so that a wrong path fails immediately
    try:
        test_image = load_image(sys.argv[1])
    except (FileNotFoundError, ValueError) as input_error:
        print(f"Error: {input_error}")
        sys.exit(1)

    # Load the model and measure the loading time
    load_start_time = time.time()
    try:
        recognizer = FormulaRecognizer()
    except FileNotFoundError as weight_error:
        print(f"Error: {weight_error}")
        sys.exit(1)
    print(f"Device: {recognizer.device}, model load: {time.time() - load_start_time:.1f}s")

    # First call includes GPU warm-up; the second call shows the steady-state speed
    for run_number in (1, 2):
        inference_start_time = time.time()
        try:
            latex_string = recognizer.recognize(test_image)
        except ValueError as recognition_error:
            print(f"Error: {recognition_error}")
            sys.exit(1)
        print(f"Run {run_number} inference: {time.time() - inference_start_time:.2f}s")

    print("Prediction:\n" + latex_string)


if __name__ == "__main__":
    main()
