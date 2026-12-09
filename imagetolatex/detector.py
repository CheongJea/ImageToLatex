"""
detector.py

Formula detection with the PDF-Extract-Kit MFD model (YOLOv8):
page image -> list of formula bounding boxes.

The model distinguishes two kinds of formulas:
    - "isolated":  display formulas on their own line(s)
    - "embedding": inline formulas inside a text line

Quick test (run from the repository root):
    python -m imagetolatex.detector examples/page_textbook.png
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from imagetolatex import config

try:
    from ultralytics import YOLO
except ImportError as import_error:
    raise ImportError("ultralytics is not installed. Run: pip install ultralytics") from import_error

# Box colors used when drawing detections (RGB)
BOX_COLORS = {"isolated": (220, 40, 40), "embedding": (30, 110, 230)}
DEFAULT_BOX_COLOR = (40, 160, 40)


@dataclass
class FormulaBox:
    """One detected formula: pixel coordinates, confidence score and formula kind."""
    left: int
    top: int
    right: int
    bottom: int
    score: float
    kind: str

    @property
    def width(self):
        """Box width in pixels."""
        return self.right - self.left

    @property
    def height(self):
        """Box height in pixels."""
        return self.bottom - self.top


class FormulaDetector:
    """Wrap the YOLO formula detector so that it is loaded once and reused."""

    def __init__(self, weights_path=config.YOLO_WEIGHTS_PATH, device=None):
        # Use the GPU when available; otherwise fall back to the CPU
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device

        # Check that the weight file exists and is not a failed download
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"YOLO weights not found: {self.weights_path}\n"
                "Download the weights into the models/ folder first."
            )

        self.model = YOLO(str(self.weights_path))
        # Class index -> class name, e.g. {0: "embedding", 1: "isolated"}
        self.class_names = self.model.names

    def detect(self, page_image,
               confidence_threshold=config.YOLO_CONFIDENCE_THRESHOLD,
               iou_threshold=config.YOLO_IOU_THRESHOLD,
               image_size=config.YOLO_IMAGE_SIZE):
        """Detect formulas in one PIL image and return a list of FormulaBox."""
        rgb_image = page_image.convert("RGB")
        if rgb_image.width == 0 or rgb_image.height == 0:
            raise ValueError("The image is empty (width or height is 0).")

        # Run YOLO on the single image (verbose=False hides per-image logs)
        prediction = self.model.predict(
            rgb_image,
            imgsz=image_size,
            conf=confidence_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False,
        )[0]

        # Convert YOLO tensors into plain Python objects, clipped to the image
        detected_boxes = []
        for coordinates, score, class_index in zip(
                prediction.boxes.xyxy.tolist(),
                prediction.boxes.conf.tolist(),
                prediction.boxes.cls.tolist()):
            left, top, right, bottom = coordinates
            detected_boxes.append(FormulaBox(
                left=max(0, int(left)),
                top=max(0, int(top)),
                right=min(rgb_image.width, int(round(right))),
                bottom=min(rgb_image.height, int(round(bottom))),
                score=float(score),
                kind=self.class_names[int(class_index)],
            ))
        return detected_boxes


def draw_detections(page_image, formula_boxes):
    """Return a copy of the image with numbered boxes drawn around each formula."""
    annotated_image = page_image.convert("RGB").copy()
    drawer = ImageDraw.Draw(annotated_image)
    line_width = max(2, annotated_image.width // 500)

    # Label font scaled to the image width (Pillow >= 10.1 supports a size;
    # older versions fall back to the small default bitmap font)
    font_size = max(14, annotated_image.width // 70)
    try:
        label_font = ImageFont.load_default(size=font_size)
    except TypeError:
        label_font = ImageFont.load_default()

    for box_number, formula_box in enumerate(formula_boxes, start=1):
        box_color = BOX_COLORS.get(formula_box.kind, DEFAULT_BOX_COLOR)
        drawer.rectangle(
            [formula_box.left, formula_box.top, formula_box.right, formula_box.bottom],
            outline=box_color, width=line_width,
        )
        # Number label in a filled tag at the top-left corner of the box
        label_text = str(box_number)
        text_left, text_top, text_right, text_bottom = drawer.textbbox((0, 0), label_text, font=label_font)
        tag_width, tag_height = text_right - text_left + 8, text_bottom - text_top + 6
        tag_left = formula_box.left
        tag_top = max(0, formula_box.top - tag_height)
        drawer.rectangle([tag_left, tag_top, tag_left + tag_width, tag_top + tag_height], fill=box_color)
        drawer.text((tag_left + 4 - text_left, tag_top + 3 - text_top), label_text, fill=(255, 255, 255), font=label_font)
    return annotated_image


def main():
    """Quick test: detect formulas in one image, print the boxes and save a visualization."""
    """Command-line quick test: detect formulas, print the boxes, save a visualization."""
    if len(sys.argv) != 2:
        print("Usage: python -m imagetolatex.detector <image_path>")
        sys.exit(1)
    image_path = Path(sys.argv[1])

    # Open the input image
    try:
        page_image = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: image file not found: {image_path}")
        sys.exit(1)
    except UnidentifiedImageError:
        print(f"Error: not a readable image file: {image_path}")
        sys.exit(1)

    # Load the detector
    load_start_time = time.time()
    try:
        detector = FormulaDetector()
    except FileNotFoundError as weight_error:
        print(f"Error: {weight_error}")
        sys.exit(1)
    print(f"Device: {detector.device}, model load: {time.time() - load_start_time:.1f}s")
    print(f"Classes: {detector.class_names}")

    # Run detection twice: the first run includes GPU warm-up
    for run_number in (1, 2):
        detection_start_time = time.time()
        formula_boxes = detector.detect(page_image)
        print(f"Run {run_number} detection: {time.time() - detection_start_time:.2f}s")

    # Print every detected box
    print(f"Detected formulas: {len(formula_boxes)}")
    for box_number, formula_box in enumerate(formula_boxes, start=1):
        print(f"  {box_number:2d}. {formula_box.kind:9s} score={formula_box.score:.2f} "
              f"box=({formula_box.left}, {formula_box.top}, {formula_box.right}, {formula_box.bottom})")

    # Save the visualization into outputs/
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = config.OUTPUTS_DIR / f"{image_path.stem}_detections.png"
    draw_detections(page_image, formula_boxes).save(output_path)
    print(f"Visualization saved: {output_path}")


if __name__ == "__main__":
    main()
