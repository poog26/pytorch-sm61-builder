"""Verify a custom sm_61 PyTorch + torchvision wheel on a real Pascal GPU."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F


def main() -> None:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA compiled: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()}")
    assert torch.cuda.is_available(), "CUDA is not available!"

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / 1024**3:.2f} GiB)")

    # 1. FP32 GEMM sanity + throughput
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float32)
    b = torch.randn(2048, 2048, device=dev, dtype=torch.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000
    assert torch.isfinite(c).all(), "Non-finite FP32 GEMM output!"
    tflops = (2 * 2048**3) / ((dt / 1000) * 1e12)
    print(f"[PASS] FP32 2048x2048 GEMM: {dt:.2f} ms ({tflops:.2f} TFLOPS)")

    # 2. FP16 storage -> FP32 upcast compute (Pascal optimal pattern!)
    w_fp16 = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    x_fp32 = torch.randn(64, 2048, device=dev, dtype=torch.float32)
    y = x_fp32 @ w_fp16.to(torch.float32)
    assert torch.isfinite(y).all(), "Non-finite FP16-storage/FP32-compute output!"
    print(f"[PASS] FP16-storage + FP32-compute: shape={tuple(y.shape)}")

    # 3. Scaled Dot-Product Attention (SDPA) in FP32
    q = torch.randn(2, 8, 512, 64, device=dev, dtype=torch.float32)
    k = torch.randn(2, 8, 512, 64, device=dev, dtype=torch.float32)
    v = torch.randn(2, 8, 512, 64, device=dev, dtype=torch.float32)
    attn = F.scaled_dot_product_attention(q, k, v)
    assert torch.isfinite(attn).all(), "Non-finite SDPA output!"
    print(f"[PASS] FP32 SDPA attention: shape={tuple(attn.shape)}")

    # 4. Conv2d (cuDNN 9 check)
    img = torch.randn(2, 32, 128, 128, device=dev, dtype=torch.float32)
    conv = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1, device=dev)
    out = conv(img)
    assert torch.isfinite(out).all(), "Non-finite Conv2d output!"
    print(f"[PASS] cuDNN Conv2d: shape={tuple(out.shape)}")

    # 5. Optional torchvision CUDA op check
    try:
        import torchvision
        from torchvision.ops import nms

        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device=dev)
        scores = torch.tensor([0.9, 0.8], device=dev)
        keep = nms(boxes, scores, 0.5)
        print(f"[PASS] torchvision {torchvision.__version__} CUDA NMS: keep={keep.tolist()}")
    except ImportError:
        print("[SKIP] torchvision not installed")

    print("ALL SM_61 CHECKS PASSED!")


if __name__ == "__main__":
    main()
