#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)
VBD_DIR="$ROOT_DIR/code/VBD"
ENV_NAME="${VBD_ENV_NAME:-vbd}"
PYTHON_VERSION="${VBD_PYTHON_VERSION:-3.10}"
TORCH_INDEX_URL="${VBD_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
INSTALL_JAX_CUDA="${VBD_INSTALL_JAX_CUDA:-0}"

case "$OSTYPE" in
  linux*) ;;
  *) echo "This script requires WSL2 Ubuntu or Linux." >&2; exit 2 ;;
esac

command -v conda >/dev/null 2>&1 || { echo "conda is required. Install Miniconda/Mambaforge in WSL2 first." >&2; exit 2; }
eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
fi
conda activate "$ENV_NAME"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export VBD_ROOT="$VBD_DIR"

python -m pip install --upgrade pip

# 1. Install PyTorch (default cu128 for RTX 5060 Blackwell / 4090)
python -m pip install torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"

# 2. Install VBD runtime dependencies (missing from VBD/setup.py)
python -m pip install \
  "lightning==2.3.3" \
  "pyyaml" \
  "tqdm" \
  "scipy" \
  "matplotlib" \
  "mediapy" \
  "pillow" \
  "immutabledict" \
  "absl-py" \
  "wandb" \
  "jupyter" \
  "ipykernel"

# 3. Install Waymax first, then enforce verified compatible pins (prevents Waymax from pulling TF 2.22 / NumPy 2 / ml-dtypes 0.7)
python -m pip install "git+https://github.com/waymo-research/waymax.git@main#egg=waymo-waymax"
python -m pip uninstall -y tensorflow tensorflow-cpu 2>/dev/null || true
if [ "$INSTALL_JAX_CUDA" = "1" ]; then
  python -m pip install "tensorflow-cpu==2.17.1" "numpy==1.26.4" "ml-dtypes==0.4.0" "jax[cuda12]==0.4.30" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
else
  python -m pip install "tensorflow-cpu==2.17.1" "numpy==1.26.4" "ml-dtypes==0.4.0" "jax==0.4.30" "jaxlib==0.4.30"
fi

# 4. Install VBD editable + write explicit UTF-8 .pth (guards against non-ASCII workspace paths on NTFS/WSL2)
python -m pip install --no-deps -e "$VBD_DIR"
SITE_PKG=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$VBD_DIR" > "$SITE_PKG/vbd_workspace.pth"

mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/vbd_memory.sh" <<'EOF'
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
EOF

echo "Environment $ENV_NAME installed. Run: conda activate $ENV_NAME"
echo "Then run: python $ROOT_DIR/code/scripts/check_env.py"
