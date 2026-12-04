# ImageToLatex

<img src="./overView.png">


# Report Link
https://www.overleaf.com/project/6b129ab485d213e9ae7006e8/share#3eefd561bc69c7029798d66534c3056aa573a79f4e5b5bf3



# EnvSetting For Linux condition

```bash
#!/usr/bin/env bash
# Sets up everything needed for img2tex/ and test.ipynb on Linux Mint 22 (CPU only).
#
#   bash doThisForLinuxMint.sh
#
# To use another environment name:  ENV_NAME=my_env bash doThisForLinuxMint.sh
set -eo pipefail

ENV_NAME="${ENV_NAME:-img2tex}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR/img2tex"

echo "== 1. System packages =="
# texlive-*: pdflatex and the packages used to check the recognized LaTeX.
# imagemagick: library behind the Python package "wand", which UniMERNet imports.
# libgl1, libglib2.0-0t64: needed by OpenCV.
sudo apt-get update
sudo apt-get install -y curl git imagemagick libgl1 libglib2.0-0t64 texlive texlive-latex-extra

echo "== 2. Miniconda =="
if command -v conda >/dev/null; then
    CONDA_DIR="$(conda info --base)"
else
    CONDA_DIR="$HOME/miniconda3"
    if [ ! -x "$CONDA_DIR/bin/conda" ]; then
        installer="$(mktemp --suffix=.sh)"
        curl -fL -o "$installer" https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
        bash "$installer" -b -p "$CONDA_DIR"
        rm "$installer"
        "$CONDA_DIR/bin/conda" init bash
    fi
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

echo "== 3. Conda environment: $ENV_NAME =="
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "The environment '$ENV_NAME' already exists, so nothing was changed."
    echo "To rebuild it, first run: conda env remove -n $ENV_NAME"
    exit 1
fi
conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.10 pip
conda activate "$ENV_NAME"

echo "== 4. Python packages =="
python -m pip install -r requirements.txt
# UniMERNet needs older versions of some packages, so it is installed second.
# pip then reports that pix2tex wants timm 0.5.4; that message can be ignored.
# "[full]" also installs JupyterLab and the kernel for test.ipynb.
python -m pip install -r requirements-unimernet.txt "unimernet[full]==0.2.3"
# The img2tex package itself. Its dependencies are already installed.
python -m pip install --no-deps -e .

echo "== 5. Check =="
python -c "import torch, unimernet.tasks, unimernet.processors, img2tex.pipeline; print('Python packages: OK')"
pdflatex --version | head -n 1

echo
echo "Done. Next:"
echo "  conda activate $ENV_NAME"
echo "  jupyter lab \"$PROJECT_DIR/test.ipynb\"    # downloads UniMERNet (1.3 GB) on the first run"
echo "  python -m img2tex.server                  # server for the Chrome extension"
echo "  img2tex-launcher install                  # optional: the extension starts the server itself"
```
