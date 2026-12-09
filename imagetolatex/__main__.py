"""
__main__.py

Command-line interface of ImageToLatex.

Usage (run from the repository root):
    python -m imagetolatex IMAGE [IMAGE ...] [-o OUTPUT_FOLDER] [--display-only] [--no-pdf]

For every input image a folder OUTPUT_FOLDER/<image name>/ is created with:
    formulas.tex     LaTeX document with all formulas in reading order
    formulas.pdf     compiled document (verifies that the LaTeX is valid)
    formulas.json    formulas with kind, score, box and LaTeX
    detections.png   input image with numbered formula boxes
    crops/           the image pieces that were sent to the recognizer
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from imagetolatex import config
from imagetolatex.detector import FormulaBox, draw_detections
from imagetolatex.latex_builder import write_latex_outputs
from imagetolatex.pipeline import ImageToLatexPipeline


def parse_arguments():
    """Define and read the command-line options."""
    argument_parser = argparse.ArgumentParser(
        prog="python -m imagetolatex",
        description="Convert formula images (single formulas or whole pages) into LaTeX.",
    )
    argument_parser.add_argument("images", nargs="+", type=Path, help="input image files (png, jpg, ...)")
    argument_parser.add_argument("-o", "--output", type=Path, default=config.OUTPUTS_DIR,
                                 help=f"output folder (default: {config.OUTPUTS_DIR})")
    argument_parser.add_argument("--display-only", action="store_true",
                                 help="ignore inline formulas and keep only display formulas")
    argument_parser.add_argument("--no-pdf", action="store_true",
                                 help="write the .tex file without compiling it to PDF")
    return argument_parser.parse_args()


def save_image_results(input_image, image_path, formula_results, pipeline, output_folder, compile_pdf):
    """Write all output files for one image and return the LaTeX build outcome."""
    output_folder.mkdir(parents=True, exist_ok=True)

    # Numbered boxes (same numbers as in the .tex / .json files). The expanded crop
    # area is drawn, because that is exactly what the recognizer read.
    ordered_boxes = [FormulaBox(*(result.crop_box or result.box), result.score, result.kind)
                     for result in formula_results]
    detections_path = output_folder / "detections.png"
    draw_detections(input_image, ordered_boxes).save(detections_path)

    # Crops sent to the recognizer, named after the formula they belong to
    crops_folder = output_folder / "crops"
    crops_folder.mkdir(exist_ok=True)
    for crop_number, (formula_index, formula_crop) in enumerate(pipeline.last_crops, start=1):
        formula_result = formula_results[formula_index]
        formula_crop.save(crops_folder / f"{formula_result.number:02d}_{formula_result.kind}_part{crop_number:02d}.png")

    # LaTeX document (+ PDF verification)
    build_outcome = write_latex_outputs(
        formula_results, output_folder, title=f"Formulas from {image_path.name}",
        image_path=detections_path, compile_pdf=compile_pdf,
    )

    # JSON with a per-formula compile check
    broken_formulas = build_outcome["broken_formulas"]
    json_records = []
    for formula_result in formula_results:
        record = asdict(formula_result)
        record["compiles"] = None if not compile_pdf else formula_result.number not in broken_formulas
        json_records.append(record)
    with open(output_folder / "formulas.json", "w", encoding="utf-8") as json_file:
        json.dump(json_records, json_file, ensure_ascii=False, indent=2)
    return build_outcome


def main():
    """Load the models once, then convert every image given on the command line."""
    arguments = parse_arguments()

    # Load both models once for all images
    print("Loading models...")
    load_start_time = time.time()
    try:
        pipeline = ImageToLatexPipeline()
    except (FileNotFoundError, ImportError) as setup_error:
        print(f"Error: {setup_error}")
        sys.exit(1)
    print(f"Models loaded on {pipeline.recognizer.device} in {time.time() - load_start_time:.1f}s")

    failed_images = 0
    for image_path in arguments.images:
        print(f"\n=== {image_path} ===")

        # Open the image; skip it (and continue with the others) if it cannot be read
        try:
            input_image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            print(f"Error: file not found: {image_path}")
            failed_images += 1
            continue
        except (UnidentifiedImageError, OSError):
            print(f"Error: not a readable image: {image_path}")
            failed_images += 1
            continue

        # Detection + recognition
        formula_results, stage_seconds = pipeline.process(input_image, include_inline=not arguments.display_only)
        print(f"{len(formula_results)} formulas (detection {stage_seconds['detection']:.2f}s, "
              f"recognition {stage_seconds['recognition']:.2f}s)")

        # Output files
        output_folder = arguments.output / image_path.stem
        build_outcome = save_image_results(input_image, image_path, formula_results, pipeline,
                                           output_folder, compile_pdf=not arguments.no_pdf)
        print(f"Saved: {build_outcome['tex_path']}")
        if build_outcome["pdf_path"]:
            print(f"Saved: {build_outcome['pdf_path']}")
        if build_outcome.get("compile_error"):
            print(f"Warning: {build_outcome['compile_error']}")
        for formula_number, error_message in build_outcome["broken_formulas"].items():
            print(f"Warning: formula ({formula_number}) does not compile: {error_message}")

    sys.exit(1 if failed_images else 0)


if __name__ == "__main__":
    main()
