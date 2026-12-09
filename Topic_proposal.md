# Topic Proposal: ImageToLatex

## 1. Problem definition

- Typing many formulas in LaTeX by hand is slow and error-prone, especially long derivations
  with sums, fractions and aligned equations.
- Formulas we want to reuse usually exist only as **images**: lecture slides, textbook scans,
  web pages, screenshots of papers.
- **Goal:** a program that takes such an image, finds every formula in it and returns
  LaTeX that can be pasted into Overleaf directly.

## 2. Input and output

| | Description |
|---|---|
| **Input** | One image: a single formula, or a whole page that mixes text and formulas (PNG, JPG, screenshot from the clipboard) |
| **Output** | `formulas.tex` (all formulas in reading order), `formulas.pdf` (compiled to verify the LaTeX), `formulas.json` (position, kind, LaTeX of each formula), and the input image with numbered formula boxes |

## 3. Proposed pipeline

```
capture image → detect formulas → crop → recognize (image → LaTeX) → post-process → document
```

| Step | Method |
|---|---|
| Formula detection | PDF-Extract-Kit MFD model (YOLOv8), finds display and inline formulas |
| Formula recognition | UniMERNet Base, pretrained encoder–decoder model for formula recognition (not an LLM) |
| Post-processing | number and label every formula box in reading order; fix bracket/format errors in the LaTeX (e.g. `\]` misread as `]`); align multi-line equations at `=`; turn "(10)" into `\tag{10}` |
| Output and verification | build a LaTeX document and compile it with `pdflatex`; formulas that do not compile are marked |

UniMERNet was chosen because it is the strongest open-source formula recognizer on the
UniMER-Test benchmark (see `Models_info.md`), particularly on complex and screen-captured formulas.

## 4. Interfaces

- **Command line:** `python -m imagetolatex image.png` for one or many images.
- **Web demo (Gradio):** upload an image or paste a screenshot (`Ctrl + V`), see the rendered
  formulas and download the `.tex` / `.pdf` files.
- **Browser extension (initial idea, future work):** capture a region of a web page and send it
  to the program. The web demo already covers the capture-and-paste workflow, so a dedicated
  extension was left as an extension of this project.

## 5. Target environment

- Main target: Linux (Ubuntu, or Windows with WSL2) with an NVIDIA GPU.
- Also runs on CPU without changes (slower: a full page takes 22–31 s on a CPU-only laptop
  with an Intel i7-1260P, compared with under 4 s on an RTX 5070 Laptop GPU; see `Models_info.md`).
