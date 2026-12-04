# ImageToLatex

<img src="./overView.png">


# Report Link
https://www.overleaf.com/project/6b129ab485d213e9ae7006e8/share#3eefd561bc69c7029798d66534c3056aa573a79f4e5b5bf3

# Env Setting (No NVIDIA GPU)
```bash
#!/usr/bin/env bash
set -e

# ImageMagick is needed by UniMERNet.
sudo apt install -y imagemagick

# Create the conda environment, unless it already exists.
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep "^imagetolatex " > /dev/null; then
    conda create -y -n imagetolatex --override-channels -c conda-forge python=3.10 pip
fi
conda activate imagetolatex

# Install the Python packages.
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install "unimernet[full]==0.2.3" albumentations==1.4.24 numpy==1.26.4
```
