"""
ImageToLatex: convert formula images into LaTeX documents.

Pipeline: formula detection (YOLO) -> cropping and reading order
-> formula recognition (UniMERNet) -> post-processing -> .tex / .pdf output.
"""

__version__ = "0.1.0"
