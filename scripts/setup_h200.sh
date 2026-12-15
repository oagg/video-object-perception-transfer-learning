#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10–3.12 (recommended: 3.11)"'
# Reuse an existing environment. --without-pip also works when ensurepip is absent.
if [ ! -x .venv/bin/python ]; then
    "$PYTHON_BIN" -m venv --without-pip .venv
fi
PROJECT_PYTHON="$PWD/.venv/bin/python"
if ! "$PROJECT_PYTHON" -m pip --version >/dev/null 2>&1; then
    BOOTSTRAP_PYTHON="${PIP_BOOTSTRAP_PYTHON:-$PYTHON_BIN}"
    "$BOOTSTRAP_PYTHON" -m pip --python "$PWD/.venv" install pip || {
        echo 'pip bootstrap failed. Set PIP_BOOTSTRAP_PYTHON to an existing Python with pip >=22.3.' >&2
        exit 1
    }
fi
"$PROJECT_PYTHON" -m pip install --upgrade pip setuptools wheel
"$PROJECT_PYTHON" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$PROJECT_PYTHON" -m pip install -r requirements-h200.txt
mkdir -p external
SAM_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
if [ ! -d external/sam2/.git ]; then
    git clone https://github.com/facebookresearch/sam2.git external/sam2
fi
git -C external/sam2 checkout "$SAM_COMMIT"
SAM2_BUILD_CUDA=0 "$PROJECT_PYTHON" -m pip install --no-build-isolation --no-deps -e external/sam2
"$PROJECT_PYTHON" -m pip install hydra-core==1.3.2 iopath==0.1.10
"$PROJECT_PYTHON" -m pip install -e .
"$PROJECT_PYTHON" -m pip freeze > external/environment.lock.txt
"$PROJECT_PYTHON" -m ipykernel install --user --name proyecto-final-cv --display-name "Proyecto Final CV (H200)"
"$PROJECT_PYTHON" -m cv_pipeline.cli doctor
