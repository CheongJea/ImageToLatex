# ImageToLatex

<img src="./overView.png">


# Report Link
https://www.overleaf.com/project/6b129ab485d213e9ae7006e8/share#3eefd561bc69c7029798d66534c3056aa573a79f4e5b5bf3

# Env Setting (NVIDIA GPU)
```bash
# ============================================================
# 1. Check the GPU and choose the PyTorch build
# ============================================================
# Must print your GPU name and "CUDA Version" (top right).
# - Native Ubuntu without a driver: run `sudo ubuntu-drivers install && sudo reboot` first.
# - WSL2: if this fails, update the NVIDIA driver on Windows, then run `wsl --shutdown` in PowerShell.
# - If the CUDA Version is lower than the table above requires, update the driver.
nvidia-smi

# Pick cu128 (compute capability >= 7.5, incl. RTX 50 series) or cu126 (5.0 - 7.0)
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
if awk "BEGIN {exit !($COMPUTE_CAP >= 7.5)}"; then TORCH_CUDA=cu128; else TORCH_CUDA=cu126; fi
echo "Compute capability: $COMPUTE_CAP -> PyTorch build: $TORCH_CUDA"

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
# 3. Get the code (this project + UniMERNet, side by side)
# ============================================================
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/CheongJea/ImageToLatex.git
git clone https://github.com/opendatalab/UniMERNet.git

# ============================================================
# 4. Python environment + PyTorch
# ============================================================
conda create -n imagetolatex python=3.10 -y
conda activate imagetolatex
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/$TORCH_CUDA

# Expected: "2.7.1+cu128 True" (or cu126), your GPU name, and its sm_XX in the list
# (compute capability (12, 0) -> sm_120, (8, 6) -> sm_86)
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.cuda.get_arch_list())"

# ============================================================
# 5. Model dependencies
# ============================================================
cd ~/projects/UniMERNet
pip install -e ".[full]"
pip install ultralytics
# Do NOT upgrade albumentations even if a warning suggests it (UniMERNet needs 1.x)

# PyTorch must still be 2.7.1+cu128 / +cu126. If not, re-run the pip command in Step 4.
python -c "import torch; print(torch.__version__)"

# ============================================================
# 6. Model weights
# ============================================================
# Formula recognition: UniMERNet Base (~1.3 GB)
python -c "from huggingface_hub import snapshot_download; snapshot_download('wanderkid/unimernet_base', local_dir='models/unimernet_base')"

# Formula detection: PDF-Extract-Kit MFD YOLOv8 (~334 MB)
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='opendatalab/pdf-extract-kit-1.0', local_dir='MFD/pdf-extract-kit', allow_patterns='models/MFD/YOLO/*')"

# Check the sizes. A file of only a few hundred bytes means the download failed: delete it and retry.
ls -lh models/unimernet_base/pytorch_model.pth              # ~1.3 GB
ls -lh MFD/pdf-extract-kit/models/MFD/YOLO/yolo_v8_ft.pt    # ~334 MB

# The checkpoint is named pytorch_model.pth, but configs/demo.yaml expects unimernet_base.pth
sed -i 's#unimernet_base/unimernet_base.pth#unimernet_base/pytorch_model.pth#' configs/demo.yaml
grep -n "pretrained:" configs/demo.yaml

# ============================================================
# 7. Verify (run from the UniMERNet directory: its config uses relative paths)
# ============================================================
cd ~/projects/UniMERNet

# 7-1. Formula recognition
# Expected: "Device: cuda, model load: ...s", "Inference: ...s", "Prediction:" + LaTeX
python ../ImageToLatex/scripts/check_install.py ../ImageToLatex/examples/example.png

# 7-2. Formula detection
# Expected: "CUDA:0 (<your GPU>)", a detection such as "1 isolated", "Results saved to .../runs/detect/predict"
# (A "NMS time limit ... exceeded" warning on the first run is GPU warm-up and can be ignored.)
yolo predict model=MFD/pdf-extract-kit/models/MFD/YOLO/yolo_v8_ft.pt source=../ImageToLatex/examples/example.png imgsz=1280 conf=0.25 iou=0.45

# 7-3. LaTeX compiler
pdflatex --version

```

# Env Setting (No NVIDIA GPU)
```bash
# No GPU on this machine, so it is fine if this command fails
nvidia-smi || echo "No NVIDIA GPU (OK, CPU mode)"

# Need at least 10GB of free space (PyTorch CPU ~1GB, model weights ~1.6GB, etc.)
df -h ~

# Check the OS (on Ubuntu-based systems, use the apt commands below as-is)
cat /etc/os-release | head -3

sudo apt update
sudo apt install -y git curl build-essential libgl1
sudo apt install -y libglib2.0-0t64 || sudo apt install -y libglib2.0-0
sudo apt install -y texlive-latex-base texlive-latex-extra
pdflatex --version | head -1

mkdir -p ~/i2l_check && cd ~/i2l_check
git clone https://github.com/CheongJea/ImageToLatex.git
cd ImageToLatex
git log --oneline -1

cd ~/i2l_check/ImageToLatex
conda env create -f environment.yml -n i2l_cpu
conda activate i2l_cpu

python --version    
conda create -n i2l_cpu python=3.10 pip -c conda-forge --override-channels -y
conda activate i2l_cpu

pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"
# Expected output: 2.7.1+cpu CUDA available: False

pip install -r requirements.txt
pip check
# Expected output: No broken requirements found.

python -c "import torch; print(torch.__version__)"
# Should still be 2.7.1+cpu (if it changed, rerun the PyTorch install command above)

cd ~/i2l_check/ImageToLatex
python scripts/download_models.py
# Expected output: both lines in the final Summary show OK (UniMERNet ~1241MB, YOLO ~334MB)

cd ~/i2l_check/ImageToLatex
time python -m imagetolatex examples/example.png examples/page_textbook.png examples/page_wikipedia.png 2>&1 | tee cpu_check_log.txt

cd ~/i2l_check/ImageToLatex
ls outputs/example outputs/page_textbook outputs/page_wikipedia
xdg-open outputs/example/formulas.pdf
xdg-open outputs/page_textbook/formulas.pdf

cd ~/i2l_check/ImageToLatex
python -m imagetolatex.web_app

cd ~/i2l_check/ImageToLatex
python scripts/analyze_models.py examples/example.png > cpu_model_analysis.txt 2>&1
grep -E '"device"|"encoder_seconds"|"decoding_seconds"|"tokens_per_second"|"inference"' cpu_model_analysis.txt
```
