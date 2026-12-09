# ImageToLatex

**Turn formula images into LaTeX.** Give ImageToLatex a screenshot, a lecture slide, a textbook scan
or a single cropped formula: it finds every formula on the page, converts each one to LaTeX in
reading order, and writes a `.tex` document that is compiled to PDF to verify the result.

- Works on single formulas **and** whole pages (display and inline formulas)
- Multi-line derivations come back aligned at `=`, with equation numbers as `\tag{...}`
- Every formula is checked with `pdflatex`; formulas that do not compile are marked
- Command-line tool and a browser demo (upload or paste a screenshot with `Ctrl + V`)
- Runs on an NVIDIA GPU (recommended) or on the CPU

https://github.com/user-attachments/assets/84d63313-8094-4e4c-84ab-6fbf01c36f70

[Download the demo video](docs/videos/demo.mp4)

<p align="center"><img src="docs/images/web_demo1.png" width="900" alt="Web demo: input and detected formulas"></p>
<p align="center"><img src="docs/images/web_demo2.png" width="900" alt="Web demo: rendered formulas and LaTeX source"></p>

| Input page with numbered formula boxes | Generated LaTeX (compiled) |
|---|---|
| <img src="docs/images/page_textbook_detections.png" width="430"> | <img src="docs/images/example_result.png" width="430"> |

---

## How it works

<img src="./overView.png">

| Step | What happens | Module |
|---|---|---|
| 1. Detection | YOLOv8 (PDF-Extract-Kit MFD) finds display and inline formulas | `imagetolatex/detector.py` |
| 2. Reading order | boxes are filtered and sorted line by line, left to right | `imagetolatex/pipeline.py` |
| 3. Cropping | each box is grown over ink the detector cut off, stopping at blank space; display formulas are split into lines | `imagetolatex/pipeline.py` |
| 4. Recognition | UniMERNet Base converts every crop to LaTeX (batched) | `imagetolatex/recognizer.py` |
| 5. Post-processing | lines are re-aligned at `=`, "(10)" becomes `\tag{10}`, misread `\]` becomes `]` | `imagetolatex/postprocess.py` |
| 6. Output | `.tex` document, `pdflatex` verification, JSON, annotated image | `imagetolatex/latex_builder.py` |

Model details, input/output tensor shapes and the experiments behind steps 3 and 5 are in
[`Models_info.md`](Models_info.md). The original proposal is in [`Topic_proposal.md`](Topic_proposal.md).

---

## Supported environments

| | Tested on | Speed (full page) |
|---|---|---|
| **NVIDIA GPU** (recommended) | Windows 11 + WSL2 Ubuntu 24.04, RTX 5070 Laptop GPU (8 GB), PyTorch 2.7.1 + CUDA 12.8 | under 4 s |
| **CPU only** | Linux Mint 22.3, Intel Core i7-1260P, 15 GiB RAM, PyTorch 2.7.1 + CPU | 22–31 s |

- OS: Linux (Ubuntu-based) or Windows 10 (21H2+) / 11 with **WSL2**. macOS and native Windows are not tested.
- Python 3.10, about 10 GB of free disk space (PyTorch + 1.6 GB of model weights).
- NVIDIA GPUs with compute capability 5.0 or higher are supported. The installer picks the PyTorch build automatically:

| Your machine | PyTorch build | `nvidia-smi` must show |
|---|---|---|
| GPU with compute capability ≥ 7.5 (RTX 20/30/40/50, GTX 16, T4, A100, ...) | `cu128` | CUDA Version ≥ 12.8 |
| GPU with compute capability 5.0–7.0 (GTX 900/1000, V100, ...) | `cu126` (not tested) | CUDA Version ≥ 12.6 |
| No NVIDIA GPU | `cpu` | – |

---

## Installation

### Windows only: prepare WSL2

Install or update the NVIDIA driver **on Windows** (skip if you have no NVIDIA GPU). Do not install a
Linux NVIDIA driver inside WSL. Then run in PowerShell as administrator, reboot, and open the **Ubuntu** terminal:

```powershell
wsl --install -d Ubuntu-24.04   # install WSL2 + Ubuntu
wsl -l -v                       # VERSION must be 2
```

Run everything below in the Ubuntu terminal, inside the Linux home folder (`~`), not under `/mnt/c/...`
(the Windows drive is very slow from WSL).

### Linux / WSL2 (GPU and CPU)

Run the commands in order, in **one terminal session** (step 1 sets a variable used in step 5).

```bash
# ============================================================
# 1. Choose the PyTorch build: GPU (cu128 / cu126) or CPU
# ============================================================
# With an NVIDIA GPU, nvidia-smi prints the GPU and "CUDA Version" (top right).
# - Native Ubuntu without a driver: run `sudo ubuntu-drivers install && sudo reboot` first.
# - WSL2: if it fails, update the driver on Windows and run `wsl --shutdown` in PowerShell.
# Without an NVIDIA GPU, nvidia-smi is missing and the CPU build is selected.
if nvidia-smi > /dev/null 2>&1; then
    nvidia-smi
    COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
    if awk "BEGIN {exit !($COMPUTE_CAP >= 7.5)}"; then TORCH_INDEX=cu128; else TORCH_INDEX=cu126; fi
else
    TORCH_INDEX=cpu
fi
echo "PyTorch build: $TORCH_INDEX"

# ============================================================
# 2. System packages
# ============================================================
sudo apt update
sudo apt install -y git curl build-essential libgl1
# OpenCV runtime library (package name differs: Ubuntu 24.04 / 22.04)
sudo apt install -y libglib2.0-0t64 || sudo apt install -y libglib2.0-0
# LaTeX compiler (compiles and verifies the generated .tex)
sudo apt install -y texlive-latex-base texlive-latex-extra

# Miniconda (skipped if conda is already installed)
if ! command -v conda > /dev/null; then
    curl -LO https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda"
    "$HOME/miniconda/bin/conda" init bash
    source ~/.bashrc
fi

# ============================================================
# 3. Get the code
# ============================================================
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/CheongJea/ImageToLatex.git
cd ImageToLatex

# ============================================================
# 4. Python 3.10 environment
# ============================================================
conda env create -f environment.yml
# If conda asks you to accept channel Terms of Service, use this instead:
#   conda create -n imagetolatex python=3.10 pip -c conda-forge --override-channels -y
conda activate imagetolatex

# ============================================================
# 5. PyTorch FIRST (from the index chosen in step 1), then the other packages
# ============================================================
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/$TORCH_INDEX
pip install -r requirements.txt
pip check
# Expected: "No broken requirements found."

# Expected: 2.7.1+cu128 True  /  2.7.1+cu126 True  /  2.7.1+cpu False
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# ============================================================
# 6. Model weights (~1.6 GB, saved in models/)
# ============================================================
python scripts/download_models.py
# Expected summary: OK UniMERNet (~1241 MB), OK YOLO (~334 MB)

# ============================================================
# 7. Check the installation with the example images
# ============================================================
python -m imagetolatex examples/example.png examples/page_textbook.png examples/page_wikipedia.png
# Expected: "Models loaded on cuda" (or cpu), then 1 / 24 / 10 formulas and no "Warning" lines.
# Results are written to outputs/<image name>/ (see "Output files" below).
```

---

## Usage

Run all commands from the repository folder with the environment activated
(`cd ~/projects/ImageToLatex && conda activate imagetolatex`).

### Command line

```bash
# One or more images (PNG, JPG, ...)
python -m imagetolatex my_formula.png lecture_slide.jpg

# Options
python -m imagetolatex page.png -o results/        # output folder (default: outputs/)
python -m imagetolatex page.png --display-only     # skip inline formulas
python -m imagetolatex page.png --no-pdf           # write .tex only, do not compile
python -m imagetolatex --help
```

### Web demo

```bash
python -m imagetolatex.web_app
# then open http://localhost:7860 in a browser (Ctrl + C in the terminal to stop)
```

Upload an image or paste a screenshot (`Win + Shift + S`, then `Ctrl + V` on the input box), press
**Convert**, and download the `.tex` / `.pdf` / `.json` files. The example images can be loaded with one click.

### Output files

For every input image a folder `outputs/<image name>/` is created:

| File | Content |
|---|---|
| `formulas.tex` | LaTeX document: the annotated input image, then every formula in reading order with its number |
| `formulas.pdf` | the compiled document (proof that the LaTeX is valid) |
| `formulas.json` | per formula: number, kind (`isolated` = display, `embedding` = inline), score, box, LaTeX, lines, equation number, `compiles` |
| `detections.png` | the input image with numbered formula boxes |
| `crops/` | the image pieces sent to the recognizer |

---

## Project structure

```
ImageToLatex/
├── imagetolatex/
│   ├── __main__.py        # command-line interface
│   ├── web_app.py         # Gradio web demo
│   ├── pipeline.py        # detection -> reading order -> cropping/line splitting -> recognition
│   ├── detector.py        # YOLOv8 formula detector wrapper + visualization
│   ├── recognizer.py      # UniMERNet wrapper (load once, batched recognition)
│   ├── postprocess.py     # LaTeX clean-up, line alignment, equation numbers
│   ├── latex_builder.py   # .tex document and pdflatex verification
│   └── config.py          # paths and model settings
├── scripts/
│   ├── download_models.py # download the pretrained weights into models/
│   ├── analyze_models.py  # model analysis (shapes, parameters, timings)
│   └── crop_experiment.py # cropping experiment (Models_info.md, section 2.6)
├── examples/              # test images
├── models/                # downloaded weights (not in Git)
├── environment.yml        # conda environment (Python 3.10)
├── requirements.txt       # pinned Python packages (tested versions)
├── Models_info.md         # model selection and analysis
└── Topic_proposal.md      # project proposal
```

---

## Performance

Measured with the example images (detection + recognition per image, models already loaded).

| Image | Formulas | GPU (RTX 5070 Laptop) | CPU (i7-1260P) |
|---|---|---|---|
| `example.png` (5-line derivation) | 1 | 3.8 s | 13.6 s |
| `page_textbook.png` | 24 | 1.7 s | 26.3 s |
| `page_wikipedia.png` | 10 | 2.8 s | 31.1 s (web demo: 21.6 s) |

The GPU time of `example.png` includes CUDA warm-up (it is the first image of the run).
Loading both models takes about 8 s once per run. More numbers: [`Models_info.md`](Models_info.md).

---

## Limitations

- Only formulas are converted; the surrounding text of a page is not recognized.
- Very small inline symbols can be misread (e.g. a single "n" or `\mathbb{R}` → `\mathsf{R}`).
- UniMERNet shrinks every input to 192 × 672 pixels. Multi-line display formulas are therefore split
  into lines; a formula whose lines are not separated by blank space is recognized as one block.
- On the CPU a page takes 22–31 s (under 4 s on the tested GPU).
- A browser extension (part of the original idea) is not implemented; the web demo's paste function covers the same workflow.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not find a version that satisfies the requirement torch==2.7.1` | the `base` environment is active: `conda activate imagetolatex` |
| `no kernel image is available for execution on the device` | wrong PyTorch build for your GPU: re-run step 1 and reinstall PyTorch |
| `torch.cuda.is_available()` is `False` with a GPU | update the NVIDIA driver; reinstall PyTorch with `--index-url` |
| `--index-url .../whl/` fails (empty build name) | `$TORCH_INDEX` was lost in a new terminal: re-run step 1, or write `cu128` / `cu126` / `cpu` |
| `ImportError: libGL.so.1` | re-run the `apt install` lines of step 2 |
| `... is not a loadable checkpoint` | a weight download failed: delete the file in `models/` and run `python scripts/download_models.py` again |
| `pip` upgrades `huggingface-hub` / `gradio` | keep the versions from `requirements.txt` (gradio 6 needs huggingface-hub ≥ 1.0, which breaks transformers 4.42.4) |
| Web demo page does not open | keep the terminal running and open `http://localhost:7860` in the Windows browser |

---

## Models and licenses

| Component | Use | License |
|---|---|---|
| [UniMERNet](https://github.com/opendatalab/UniMERNet) (Base, [weights](https://huggingface.co/wanderkid/unimernet_base)) | formula recognition | Apache-2.0 |
| [PDF-Extract-Kit](https://github.com/opendatalab/PDF-Extract-Kit) MFD ([weights](https://huggingface.co/opendatalab/pdf-extract-kit-1.0)) | formula detection | AGPL-3.0 |
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | detector runtime | AGPL-3.0 |
| [Gradio](https://github.com/gradio-app/gradio) | web demo | Apache-2.0 |

The model weights are downloaded from their original sources by `scripts/download_models.py` and are not
redistributed in this repository.

Example images: `examples/example.png` is an equation from a paper written by team member Hansu Kim;
`examples/page_textbook.png` and `examples/page_wikipedia.png` are demo images from the UniMERNet repository (Apache-2.0).

---

## Team

| Member | GitHub | Main contributions |
|---|---|---|
| Seungheon Lee | [ssarison1](https://github.com/ssarison1) | Pipeline and module development, model analysis, documentation, GPU verification |
| Hansu Kim | [CheongJea](https://github.com/CheongJea) | Topic proposal, code review and merges, CPU verification (#8), report |
