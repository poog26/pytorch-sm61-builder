# pytorch-sm61-builder

Reproducible Docker build pipeline for compiling modern **PyTorch (`v2.15.0+`)** and **`torchvision`** Linux wheels targeting **NVIDIA Pascal (`sm_61`)** GPUs — GTX 1050, GTX 1050 Ti, GTX 1060, GTX 1070, GTX 1070 Ti, GTX 1080, GTX 1080 Ti, and Titan X (Pascal).

## Why this exists

Official PyTorch CUDA wheels dropped `sm_61` (Pascal) support starting in PyTorch 2.7 to shrink wheel sizes, and CUDA 13 removed `sm_61` code generation entirely. However, **CUDA 12.8 still supports `sm_61`** and modern PyTorch (`v2.15.0`) still compiles cleanly against CUDA 12.8 when targeted specifically to `TORCH_CUDA_ARCH_LIST="6.1"`.

Building a single-architecture `sm_61` wheel gives Pascal GPUs:
- Modern PyTorch 2.15+ & `transformers` 5.x / ComfyUI / `diffusers` compatibility on Python 3.12
- Smaller wheel size (only `sm_61` kernels embedded instead of 7+ GPU architectures)
- Fast linking with `lld` and lean builds (multi-GPU NCCL/FlashAttention/test targets disabled)
- Optional **distributed compilation via `distcc`** so you can offload C++ host compilation to a faster second machine while the build host runs `nvcc` and linking

> **Pascal tip (FP16 storage + FP32 compute):** Consumer Pascal GPUs (`sm_61`) throttle pure FP16 arithmetic to 1/64th speed, *not* FP16 VRAM reads. Keep weights stored in FP16/GGUF to halve VRAM usage and compute in FP32 (ComfyUI does this automatically via `manual_cast` on `sm_61`).

---

## Quick Start (Single Machine)

Requires Docker (no GPU needed during compilation; tested with `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`).

```bash
git clone https://github.com/poog26/pytorch-sm61-builder.git
cd pytorch-sm61-builder

docker build -t pytorch-sm61-builder .

mkdir -p build wheels
docker run --rm \
  -v "$(pwd)/build:/build" \
  -v "$(pwd)/wheels:/wheels" \
  -e PYTORCH_TAG=v2.15.0 \
  -e TORCHVISION_TAG=v0.29.2 \
  -e MAX_JOBS="$(nproc)" \
  -e NVCC_JOBS=3 \
  pytorch-sm61-builder
```

Output wheels are written to `./wheels/`:
- `torch-2.15.0+cu128sm61-cp312-cp312-linux_x86_64.whl`
- `torchvision-0.29.2+cu128sm61-cp312-cp312-linux_x86_64.whl`

---

## Distributed Compilation (Share Build Across Two PCs)

PyTorch compiles ~2,500 host C++ files (`g++-13`) and ~400 CUDA files (`nvcc`). You can offload the C++ files to a faster secondary Linux or Windows/WSL2 PC via `distcc` while the build host compiles `.cu` files (capped by `scripts/nvcc-limit`) and handles final `lld` linking.

### 1. Start the `distccd` worker on the faster PC (Linux or WSL2)
Both machines must run **GCC 13 (`g++-13`)** to match the Ubuntu 24.04 builder container:

```bash
sudo ./scripts/start-distcc-worker.sh 12 3632
```

### 2. Expose the worker to the build host (zero firewall changes)
From the worker PC, open a reverse SSH tunnel to the build host:

```bash
ssh -N -c aes128-gcm@openssh.com -R 127.0.0.1:3632:127.0.0.1:3632 <build-host>
```

### 3. Run the builder with `--network host` and `DISTCC_HOSTS`
On the build host:

```bash
docker run --rm --network host \
  -v "$(pwd)/build:/build" \
  -v "$(pwd)/wheels:/wheels" \
  -e DISTCC_HOSTS="127.0.0.1:3632/12,lzo localhost/2" \
  -e MAX_JOBS=14 \
  -e NVCC_JOBS=3 \
  pytorch-sm61-builder
```

---

## Installing & Verifying the Built Wheels

On your Linux machine with a Pascal GPU and NVIDIA driver **580.xx** (final legacy driver branch for Pascal):

```bash
python3.12 -m venv venv
source venv/bin/activate

# Install CUDA 12.8 / cuDNN 9.8 runtime libraries (if not installed system-wide).
# IMPORTANT: Pin nvidia-cudnn-cu12==9.8.0.87 — newer cuDNN 9.29+ dropped SM < 7.5 (Pascal)!
pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.8.0.87" \
            nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 \
            nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cufile-cu12

# Install your custom sm_61 wheels
pip install --no-deps wheels/torch-*.whl wheels/torchvision-*.whl
pip install numpy pillow typing_extensions sympy networkx jinja2 filelock fsspec

# Run GPU verification (FP32 GEMM, FP16-storage/FP32-compute, SDPA, cuDNN, NMS)
NV_LIBS=$(python -c 'import glob,site; print(":".join(glob.glob(site.getsitepackages()[0]+"/nvidia/*/lib")))')
LD_LIBRARY_PATH="$NV_LIBS" python scripts/verify_sm61.py
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `PYTORCH_TAG` | `v2.15.0` | PyTorch Git tag to build |
| `TORCHVISION_TAG` | `v0.29.2` | Matching `torchvision` Git tag |
| `BUILD_TORCHVISION` | `1` | Set to `0` to build only `torch` |
| `CUDA_ARCH` | `6.1` | Target CUDA compute capability (`6.1` = Pascal GTX 10-series) |
| `LOCAL_SUFFIX` | `cu128sm61` | PEP 440 local version suffix |
| `MAX_JOBS` | `$(nproc)` | Total Ninja parallel jobs |
| `NVCC_JOBS` | `3` | Max concurrent `nvcc` processes (via `nvcc-limit` flock semaphore) |
| `DISTCC_HOSTS` | *(empty)* | Optional `distcc` host spec for distributed C++ compilation |

## License

MIT — see [LICENSE](LICENSE).
