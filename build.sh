#!/usr/bin/env bash
# Reproducible builder for modern PyTorch + torchvision wheels targeting NVIDIA Pascal (sm_61)
# using CUDA 12.8.1 + cuDNN 9 (the last CUDA branch supporting sm_61 codegen).
set -euo pipefail

PYTORCH_TAG="${PYTORCH_TAG:-v2.15.0}"
TORCHVISION_TAG="${TORCHVISION_TAG:-v0.29.2}"
CUDA_ARCH="${CUDA_ARCH:-6.1}"
CUDA_ARCH_NUM="${CUDA_ARCH/./}"
LOCAL_SUFFIX="${LOCAL_SUFFIX:-cu128sm61}"
BUILD_TORCHVISION="${BUILD_TORCHVISION:-1}"
MAX_JOBS="${MAX_JOBS:-$(nproc)}"
NVCC_JOBS="${NVCC_JOBS:-3}"
DISTCC_HOSTS="${DISTCC_HOSTS:-}"

SRC_DIR="${SRC_DIR:-/build}"
OUT_DIR="${OUT_DIR:-/wheels}"
mkdir -p "$SRC_DIR" "$OUT_DIR"

echo "=== PyTorch sm_${CUDA_ARCH_NUM} Builder ==="
echo "  PYTORCH_TAG      = ${PYTORCH_TAG}"
echo "  TORCHVISION_TAG  = ${TORCHVISION_TAG} (enabled=${BUILD_TORCHVISION})"
echo "  CUDA_ARCH        = ${CUDA_ARCH} (sm_${CUDA_ARCH_NUM})"
echo "  MAX_JOBS         = ${MAX_JOBS} (NVCC_JOBS=${NVCC_JOBS})"
echo "  DISTCC_HOSTS     = ${DISTCC_HOSTS:-<local only>}"

if [ -n "$DISTCC_HOSTS" ]; then
    echo ">>> Verifying distcc cluster (${DISTCC_HOSTS})..."
    echo 'int add(int a, int b) { return a + b; }' > /tmp/distcc_probe.cpp
    DISTCC_HOSTS="$DISTCC_HOSTS" DISTCC_FALLBACK=1 distcc g++-13 -c /tmp/distcc_probe.cpp -o /tmp/distcc_probe.o
    rm -f /tmp/distcc_probe.cpp /tmp/distcc_probe.o
    export DISTCC_HOSTS
    export DISTCC_FALLBACK=1
    export CMAKE_C_COMPILER_LAUNCHER=distcc
    export CMAKE_CXX_COMPILER_LAUNCHER=distcc
fi

# 1. Clone sources (shallow for speed & minimal disk)
cd "$SRC_DIR"
if [ ! -d pytorch ]; then
    echo ">>> Cloning pytorch ${PYTORCH_TAG}..."
    git clone --depth 1 --branch "$PYTORCH_TAG" --recurse-submodules --shallow-submodules -j 4 \
        https://github.com/pytorch/pytorch.git
fi
if [ "$BUILD_TORCHVISION" = "1" ] && [ ! -d vision ]; then
    echo ">>> Cloning torchvision ${TORCHVISION_TAG}..."
    git clone --depth 1 --branch "$TORCHVISION_TAG" https://github.com/pytorch/vision.git
fi

# 2. Prepare Python 3.12 build venv
if [ ! -d "${SRC_DIR}/build-venv" ]; then
    python3.12 -m venv "${SRC_DIR}/build-venv"
fi
# shellcheck disable=SC1091
source "${SRC_DIR}/build-venv/bin/activate"
pip install -q --upgrade pip wheel setuptools packaging typing_extensions pyyaml numpy \
    jinja2 filelock sympy networkx build scikit-build-core cmake ninja

# 3. Build PyTorch wheel (PEP 517 scikit-build-core)
cd "${SRC_DIR}/pytorch"
pip install -q -r requirements.txt 2>/dev/null || true

PT_VER="${PYTORCH_TAG#v}"
export PYTORCH_BUILD_VERSION="${PT_VER}+${LOCAL_SUFFIX}"
export PYTORCH_BUILD_NUMBER=1
export TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}"
export CMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH_NUM}"
export USE_CUDA=1
export USE_CUDNN=1
export USE_MEM_EFF_ATTENTION=1
export USE_FLASH_ATTENTION=0
export USE_NCCL=0
export USE_GLOO=0
export USE_MPI=0
export USE_KINETO=0
export USE_CUSPARSELT=0
export USE_FBGEMM=0
export USE_DISTRIBUTED=1
export BUILD_TEST=0
export USE_NINJA=1
export CC=gcc-13
export CXX=g++-13
export NVCC_JOBS
export CMAKE_CUDA_COMPILER_LAUNCHER=/usr/local/bin/nvcc-limit
export CMAKE_CUDA_FLAGS="-Wno-deprecated-gpu-targets"
export CMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
export CMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld"
export CMAKE_MODULE_LINKER_FLAGS="-fuse-ld=lld"
export MAX_JOBS

echo ">>> Building torch ${PYTORCH_BUILD_VERSION}..."
t0=$(date +%s)
python -m build --wheel --no-isolation
t1=$(date +%s)
echo ">>> torch wheel built in $(( (t1 - t0) / 60 ))m $(( (t1 - t0) % 60 ))s"
cp -v dist/torch-*.whl "$OUT_DIR/"

# Bundle OpenBLAS/gfortran into torch/lib so the wheel works across Arch/Fedora/Debian/Ubuntu
python - <<'PY'
import base64, glob, hashlib, os, shutil, zipfile
whl = sorted(glob.glob(os.environ.get("OUT_DIR", "/wheels") + "/torch-*.whl"))[-1]
tmp = "/tmp/repack-torch"
shutil.rmtree(tmp, ignore_errors=True)
with zipfile.ZipFile(whl, "r") as z:
    z.extractall(tmp)
torch_lib = os.path.join(tmp, "torch", "lib")
for src in (
    "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
    "/usr/lib/x86_64-linux-gnu/libgfortran.so.5",
    "/usr/lib/x86_64-linux-gnu/libquadmath.so.0",
):
    if os.path.exists(src):
        dst = os.path.join(torch_lib, os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy2(os.path.realpath(src), dst)
dist_info = glob.glob(os.path.join(tmp, "torch-*.dist-info"))[0]
rec_path = os.path.join(dist_info, "RECORD")
rel_rec = os.path.relpath(rec_path, tmp)
lines = []
with zipfile.ZipFile(whl + ".new", "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for root, _, files in os.walk(tmp):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, tmp)
            if rel == rel_rec:
                continue
            zout.write(full, rel)
            h = hashlib.sha256(open(full, "rb").read()).digest()
            b64 = base64.urlsafe_b64encode(h).rstrip(b"=").decode()
            lines.append(f"{rel},sha256={b64},{os.path.getsize(full)}")
    lines.append(f"{rel_rec},,")
    zout.writestr(rel_rec, "\n".join(lines) + "\n")
os.replace(whl + ".new", whl)
shutil.rmtree(tmp, ignore_errors=True)
print("Bundled OpenBLAS/gfortran into", whl)
PY

# 4. Build matching torchvision wheel
if [ "$BUILD_TORCHVISION" = "1" ]; then
    echo ">>> Installing built torch wheel to compile torchvision..."
    pip install --force-reinstall --no-deps "${OUT_DIR}"/torch-"${PT_VER}"*.whl
    cd "${SRC_DIR}/vision"
    git config --global --add safe.directory "${SRC_DIR}/vision" 2>/dev/null || true
    TV_VER="${TORCHVISION_TAG#v}"
    export BUILD_VERSION="${TV_VER}+${LOCAL_SUFFIX}"
    export FORCE_CUDA=1
    python -m build --wheel --no-isolation
    cp -v dist/torchvision-*.whl "$OUT_DIR/"
fi

echo "=== Build complete! Output wheels in ${OUT_DIR}: ==="
ls -lh "$OUT_DIR"/*.whl
