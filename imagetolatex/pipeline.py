"""
pipeline.py

Full recognition pipeline for one image:
    1. detect formulas with YOLO (detector.py)
    2. filter weak detections and sort the boxes in reading order
    3. crop each formula: grow the detector box over ink that it cut off,
       stop at blank space (so neighboring text lines are not included),
       then add a white border; multi-line display formulas are split into lines
    4. recognize all crops with UniMERNet in batches (recognizer.py)
    5. re-assemble split lines into one aligned formula (postprocess.py)

If no formula is detected (for example, the input is already a tightly
cropped formula), the whole image is recognized as one display formula.

Quick test (run from the repository root):
    python -m imagetolatex.pipeline examples/page_textbook.png
"""
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from imagetolatex import config
from imagetolatex.detector import FormulaBox, FormulaDetector, draw_detections
from imagetolatex.postprocess import align_lines, build_display_latex
from imagetolatex.recognizer import FormulaRecognizer

# Minimum detection score per formula kind. Inline boxes are small and
# produce more false positives (e.g. a UI checkbox icon scored 0.46 on the
# Wikipedia test page), so they need a higher score.
MIN_SCORE_BY_KIND = {"isolated": 0.25, "embedding": 0.50}

# ---- Cropping settings (chosen with crop_experiment.py) ----
# Grayscale value below which a pixel counts as ink (light gray page borders are ignored)
INK_THRESHOLD = 160
# Display formulas may continue across small horizontal gaps (e.g. "L" before "(w, b)"):
# gaps up to this fraction of the box height are bridged. Inline formulas bridge no gap,
# because the next word on the same text line is only a space away.
DISPLAY_HORIZONTAL_GAP_RATIO = 0.08
# Maximum growth of a box, as a fraction of its width / height
MAX_HORIZONTAL_GROWTH_RATIO = 0.30
MAX_VERTICAL_GROWTH_RATIO = 0.15
# White border added around every crop, as a fraction of the crop height (at least 4 pixels)
WHITE_BORDER_RATIO = 0.08

# ---- Line splitting of multi-line display formulas ----
# UniMERNet resizes every input to 192 x 672 pixels, so a 5-line derivation
# becomes too small to read reliably. Display formulas are therefore split
# into lines, each line is recognized separately, and the lines are aligned again.
# A blank gap must be at least this many pixels (or this fraction of the area height)
LINE_GAP_MIN_PIXELS = 5
LINE_GAP_MIN_RATIO = 0.01
# Line pieces lower than this are noise and are ignored
MIN_LINE_HEIGHT_PIXELS = 4

# Two boxes are on the same text line when their vertical overlap is at
# least this fraction of the smaller box height
SAME_LINE_OVERLAP_RATIO = 0.5


@dataclass
class FormulaResult:
    """One recognized formula with its reading-order number and location."""
    number: int
    kind: str
    score: float
    box: tuple
    latex: str
    # For a display formula split into lines: the raw LaTeX of each line
    line_latex: list = field(default_factory=list)
    # Equation number found in the image, e.g. "10" for "(10)"
    equation_number: str = None


def filter_boxes(formula_boxes, include_inline=True):
    """Remove low-score boxes and (optionally) inline formulas."""
    kept_boxes = []
    for formula_box in formula_boxes:
        if formula_box.kind == "embedding" and not include_inline:
            continue
        if formula_box.score < MIN_SCORE_BY_KIND.get(formula_box.kind, 0.25):
            continue
        kept_boxes.append(formula_box)
    return kept_boxes


def sort_reading_order(formula_boxes):
    """Sort boxes line by line (top to bottom), then left to right within a line."""
    text_lines = []  # each line: {"top", "bottom", "boxes"}
    for formula_box in sorted(formula_boxes, key=lambda box: box.top):
        placed = False
        for text_line in text_lines:
            # Vertical overlap between this box and the existing line
            overlap = min(text_line["bottom"], formula_box.bottom) - max(text_line["top"], formula_box.top)
            smaller_height = max(1, min(text_line["bottom"] - text_line["top"], formula_box.height))
            if overlap / smaller_height >= SAME_LINE_OVERLAP_RATIO:
                text_line["boxes"].append(formula_box)
                text_line["top"] = min(text_line["top"], formula_box.top)
                text_line["bottom"] = max(text_line["bottom"], formula_box.bottom)
                placed = True
                break
        if not placed:
            text_lines.append({"top": formula_box.top, "bottom": formula_box.bottom, "boxes": [formula_box]})

    # Lines from top to bottom, boxes inside each line from left to right
    ordered_boxes = []
    for text_line in sorted(text_lines, key=lambda line: line["top"]):
        ordered_boxes.extend(sorted(text_line["boxes"], key=lambda box: box.left))
    return ordered_boxes


def find_ink_line(ink_mask, start, stop, step, span, along_columns):
    """Return the first column (or row) index in range(start, stop, step) containing ink
    within `span` (row range for columns, column range for rows); None if there is none."""
    for index in range(start, stop, step):
        if along_columns:
            line_pixels = ink_mask[span[0]:span[1], index]
        else:
            line_pixels = ink_mask[index, span[0]:span[1]]
        if line_pixels.any():
            return index
    return None


def expand_box_over_ink(ink_mask, formula_box):
    """Grow the box while ink touches its border, so that characters cut by the
    detector are kept. Growth stops at blank space (display formulas may bridge
    small horizontal gaps), so neighboring text lines are not pulled in."""
    image_height, image_width = ink_mask.shape
    left, top, right, bottom = formula_box.left, formula_box.top, formula_box.right, formula_box.bottom

    horizontal_gap = int(formula_box.height * DISPLAY_HORIZONTAL_GAP_RATIO) if formula_box.kind == "isolated" else 0
    max_horizontal = int(formula_box.width * MAX_HORIZONTAL_GROWTH_RATIO)
    max_vertical = int(formula_box.height * MAX_VERTICAL_GROWTH_RATIO)
    left_limit, right_limit = max(0, left - max_horizontal), min(image_width, right + max_horizontal)
    top_limit, bottom_limit = max(0, top - max_vertical), min(image_height, bottom + max_vertical)

    # Repeat until no side moves (growing one side can expose ink on another)
    box_changed = True
    while box_changed:
        box_changed = False
        # Left: search up to `horizontal_gap` blank columns beyond the edge
        ink_column = find_ink_line(ink_mask, left - 1, max(left_limit, left - 1 - horizontal_gap) - 1, -1,
                                   (top, bottom), along_columns=True)
        if ink_column is not None:
            left, box_changed = ink_column, True
        # Right
        ink_column = find_ink_line(ink_mask, right, min(right_limit, right + 1 + horizontal_gap), 1,
                                   (top, bottom), along_columns=True)
        if ink_column is not None:
            right, box_changed = ink_column + 1, True
        # Top: only directly touching ink (no gap), so the line above stays out
        ink_row = find_ink_line(ink_mask, top - 1, max(top_limit, top - 1) - 1, -1,
                                (left, right), along_columns=False)
        if ink_row is not None:
            top, box_changed = ink_row, True
        # Bottom
        ink_row = find_ink_line(ink_mask, bottom, min(bottom_limit, bottom + 1), 1,
                                (left, right), along_columns=False)
        if ink_row is not None:
            bottom, box_changed = ink_row + 1, True

    return left, top, right, bottom


def add_white_border(formula_crop):
    """Surround a crop with a white border proportional to its height."""
    border_size = max(4, int(formula_crop.height * WHITE_BORDER_RATIO))
    return ImageOps.expand(formula_crop, border=border_size, fill=(255, 255, 255))


def split_into_lines(ink_mask, crop_area):
    """Split a display-formula area into text lines at fully blank pixel rows.

    Returns a list of (top, bottom) row ranges in page coordinates. Lines of an
    aligned derivation are separated by blank rows (8-13 px in the test images;
    6 px before an equation number "(10)"),
    while the parts of one line (fraction, limits of a sum) are not; brackets
    that span several rows (matrices, cases) also prevent a split."""
    left, top, right, bottom = crop_area
    row_has_ink = ink_mask[top:bottom, left:right].any(axis=1)
    minimum_gap = max(LINE_GAP_MIN_PIXELS, int((bottom - top) * LINE_GAP_MIN_RATIO))

    line_ranges = []
    line_start = None
    blank_run = 0
    for row_offset, has_ink in enumerate(row_has_ink):
        if has_ink:
            if line_start is None:
                line_start = row_offset
            blank_run = 0
        elif line_start is not None:
            blank_run += 1
            # A long enough blank run ends the current line
            if blank_run >= minimum_gap:
                line_ranges.append((top + line_start, top + row_offset - blank_run + 1))
                line_start = None
                blank_run = 0
    if line_start is not None:
        line_ranges.append((top + line_start, top + len(row_has_ink) - blank_run))

    # Ignore specks that are only a few pixels tall
    return [(line_top, line_bottom) for line_top, line_bottom in line_ranges
            if line_bottom - line_top >= MIN_LINE_HEIGHT_PIXELS]


class ImageToLatexPipeline:
    """Load both models once and convert images into ordered LaTeX formulas."""

    def __init__(self):
        self.detector = FormulaDetector()
        self.recognizer = FormulaRecognizer()
        self.last_crops = []

    def process(self, input_image, include_inline=True, batch_size=8):
        """Return (list of FormulaResult in reading order, dict of stage timings)."""
        page_image = input_image.convert("RGB")
        stage_seconds = {}

        # 1. Detection
        start_time = time.time()
        detected_boxes = self.detector.detect(page_image)
        stage_seconds["detection"] = time.time() - start_time

        # 2. Filtering and reading order
        ordered_boxes = sort_reading_order(filter_boxes(detected_boxes, include_inline))

        # Fallback: no formula found -> treat the whole image as one display formula
        if not ordered_boxes:
            ordered_boxes = [FormulaBox(0, 0, page_image.width, page_image.height, 0.0, "isolated")]

        # 3. Cropping: one crop per formula, or one crop per line for multi-line display formulas
        start_time = time.time()
        ink_mask = np.array(page_image.convert("L")) < INK_THRESHOLD
        all_crops = []          # every image sent to the recognizer
        crop_owners = []        # index of the formula that each crop belongs to
        for formula_index, formula_box in enumerate(ordered_boxes):
            left, top, right, bottom = expand_box_over_ink(ink_mask, formula_box)
            line_ranges = split_into_lines(ink_mask, (left, top, right, bottom)) if formula_box.kind == "isolated" else []
            if len(line_ranges) >= 2:
                for line_top, line_bottom in line_ranges:
                    all_crops.append(add_white_border(page_image.crop((left, line_top, right, line_bottom))))
                    crop_owners.append(formula_index)
            else:
                all_crops.append(add_white_border(page_image.crop((left, top, right, bottom))))
                crop_owners.append(formula_index)
        self.last_crops = list(zip(crop_owners, all_crops))  # kept for saving / inspection

        # 4. Batched recognition of all crops at once
        crop_latex_strings = self.recognizer.recognize_batch(all_crops, batch_size=batch_size)
        stage_seconds["recognition"] = time.time() - start_time

        # Group the recognized lines by formula and build the final LaTeX
        latex_by_formula = [[] for _ in ordered_boxes]
        for formula_index, latex_string in zip(crop_owners, crop_latex_strings):
            latex_by_formula[formula_index].append(latex_string)

        formula_results = []
        for formula_index, (formula_box, line_latex) in enumerate(zip(ordered_boxes, latex_by_formula)):
            result = FormulaResult(
                number=formula_index + 1,
                kind=formula_box.kind,
                score=round(formula_box.score, 3),
                box=(formula_box.left, formula_box.top, formula_box.right, formula_box.bottom),
                latex=line_latex[0],
            )
            if len(line_latex) >= 2:
                aligned_body, equation_number = align_lines(line_latex)
                result.latex = build_display_latex(aligned_body, equation_number)
                result.line_latex = line_latex
                result.equation_number = equation_number
            formula_results.append(result)
        return formula_results, stage_seconds


def main():
    """Command-line quick test: run the pipeline and save JSON + visualization."""
    if len(sys.argv) != 2:
        print("Usage: python -m imagetolatex.pipeline <image_path>")
        sys.exit(1)
    image_path = Path(sys.argv[1])

    # Open the input image
    try:
        input_image = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: image file not found: {image_path}")
        sys.exit(1)
    except UnidentifiedImageError:
        print(f"Error: not a readable image file: {image_path}")
        sys.exit(1)

    # Load both models
    load_start_time = time.time()
    try:
        pipeline = ImageToLatexPipeline()
    except FileNotFoundError as weight_error:
        print(f"Error: {weight_error}")
        sys.exit(1)
    print(f"Models loaded: {time.time() - load_start_time:.1f}s")

    # Run the pipeline
    formula_results, stage_seconds = pipeline.process(input_image)
    print(f"Detection: {stage_seconds['detection']:.2f}s, "
          f"recognition of {len(formula_results)} formulas: {stage_seconds['recognition']:.2f}s")
    for result in formula_results:
        print(f"{result.number:2d}. [{result.kind}] {result.latex}")

    # Save results (JSON) and the numbered visualization into outputs/
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = config.OUTPUTS_DIR / f"{image_path.stem}_formulas.json"
    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump([asdict(result) for result in formula_results], json_file, ensure_ascii=False, indent=2)

    ordered_boxes = [FormulaBox(*result.box, result.score, result.kind) for result in formula_results]
    visualization_path = config.OUTPUTS_DIR / f"{image_path.stem}_ordered.png"
    draw_detections(input_image, ordered_boxes).save(visualization_path)
    # Save every crop that was sent to the recognizer (numbered like the results)
    crops_folder = config.OUTPUTS_DIR / f"{image_path.stem}_crops"
    crops_folder.mkdir(parents=True, exist_ok=True)
    for crop_number, (formula_index, formula_crop) in enumerate(pipeline.last_crops, start=1):
        result = formula_results[formula_index]
        formula_crop.save(crops_folder / f"{result.number:02d}_{result.kind}_part{crop_number:02d}.png")
    print(f"Saved: {json_path}\nSaved: {visualization_path}\nSaved: {crops_folder}/")


if __name__ == "__main__":
    main()
