"""Run one Frontline MLX trainer on an NVIDIA GPU. Never silently train on the CPU."""

import os
import runpy
import sys
import sysconfig
from pathlib import Path


def select_cuda(mx):
    if sys.platform != "linux" or not mx.cuda.is_available():
        sys.exit("MLX CUDA is unavailable. Check the NVIDIA driver and install mlx[cuda13].")
    mx.set_default_device(mx.gpu)
    # Force execution now so a missing driver or incompatible GPU fails before any export.
    x = mx.ones((16, 16), dtype=mx.float32)
    if (x @ x)[0, 0].item() != 16 or mx.default_device() != mx.gpu:
        sys.exit("MLX CUDA device check failed.")
    print(f"MLX CUDA on {mx.device_info(mx.gpu)['device_name']}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: cuda_train.py TRAINER [arguments]")
    # The CUDA 13 wheels share one toolkit directory inside the virtual environment.
    toolkit = Path(sysconfig.get_path("purelib")) / "nvidia/cu13"
    if (toolkit / "include/cuda_runtime.h").is_file() and not os.environ.get("CUDA_PATH"):
        os.environ.setdefault("CUDA_HOME", str(toolkit))
    if Path(sys.argv[1]).name == "train_gait.py":
        # The recurrent gait fit scores 360 ticks and exports 600 more.
        os.environ.setdefault("MLX_CUDA_GRAPH_CACHE_SIZE", "4096")
    import mlx.core as mx

    select_cuda(mx)
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0], run_name="__main__")
