"""
crop_experiment.py

Experiment behind the cropping strategy of imagetolatex/pipeline.py
(results: Models_info.md, section 2.6). It finds out why multi-line formulas
were recognized worse after cropping than when the whole image was used.

For the largest "isolated" formula of each test image, this script recognizes
five versions of the crop and prints the LaTeX for each one:
    A. whole image (no cropping)
    B. exact detector box
    C. box + 8% margin taken from the page   (first pipeline version)
    D. exact box + 8% white padding added around it
    E. box + 3 px margin from the page + 8% white padding
The crops are saved in outputs/crop_experiment/ so they can be inspected.

Run from the repository root:
    python scripts/crop_experiment.py
"""
import sys
import time
from pathlib import Path

# Make the imagetolatex package importable when the script is run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageOps  # noqa: E402

from imagetolatex import config  # noqa: E402
from imagetolatex.detector import FormulaDetector  # noqa: E402
from imagetolatex.recognizer import FormulaRecognizer  # noqa: E402

# Test images, relative to the repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES = [PROJECT_ROOT / "examples" / "example.png", PROJECT_ROOT / "examples" / "page_textbook.png"]
MARGIN_RATIO = 0.08
SMALL_MARGIN_PIXELS = 3


def crop_from_page(page_image, box, margin):
    """Crop the box enlarged by `margin` pixels of real page content."""
    return page_image.crop((
        max(0, box.left - margin),
        max(0, box.top - margin),
        min(page_image.width, box.right + margin),
        min(page_image.height, box.bottom + margin),
    ))


def add_white_padding(formula_image, padding):
    """Surround the image with a white border of `padding` pixels."""
    return ImageOps.expand(formula_image, border=padding, fill=(255, 255, 255))


def main():
    """Detect the largest display formula of each test image and recognize five crop variants."""
    # Load both models once
    try:
        detector = FormulaDetector()
        recognizer = FormulaRecognizer()
    except FileNotFoundError as weight_error:
        print(f"Error: {weight_error}")
        sys.exit(1)

    output_folder = config.OUTPUTS_DIR / "crop_experiment"
    output_folder.mkdir(parents=True, exist_ok=True)

    for image_path in TEST_IMAGES:
        # Open the test image
        try:
            page_image = Image.open(image_path).convert("RGB")
        except (FileNotFoundError, OSError) as image_error:
            print(f"Skipping {image_path}: {image_error}")
            continue

        # Pick the largest display formula found by the detector
        isolated_boxes = [box for box in detector.detect(page_image) if box.kind == "isolated"]
        if not isolated_boxes:
            print(f"Skipping {image_path}: no isolated formula detected")
            continue
        target_box = max(isolated_boxes, key=lambda box: box.width * box.height)
        margin = max(2, int(target_box.height * MARGIN_RATIO))
        print(f"\n===== {image_path}  box=({target_box.left}, {target_box.top}, "
              f"{target_box.right}, {target_box.bottom})  margin={margin}px =====")

        # Build the five crop variants
        exact_crop = crop_from_page(page_image, target_box, 0)
        crop_variants = {
            "A_whole_image": page_image,
            "B_exact_box": exact_crop,
            "C_page_margin": crop_from_page(page_image, target_box, margin),
            "D_white_padding": add_white_padding(exact_crop, margin),
            "E_small_margin_white_padding": add_white_padding(
                crop_from_page(page_image, target_box, SMALL_MARGIN_PIXELS), margin),
        }

        # Recognize each variant and save the crop for inspection
        for variant_name, variant_image in crop_variants.items():
            variant_image.save(output_folder / f"{Path(image_path).stem}_{variant_name}.png")
            start_time = time.time()
            latex_string = recognizer.recognize(variant_image)
            print(f"\n--- {variant_name} ({time.time() - start_time:.1f}s)\n{latex_string}")

    print(f"\nCrops saved in: {output_folder}")


if __name__ == "__main__":
    main()
