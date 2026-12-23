"""分轨设备选择、显存检查和失败回退。各模型单独决策。"""

import logging
import os
import subprocess
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

import torch

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CudaProviderError(RuntimeError):
    """ONNX Runtime 无法启动或执行 CUDA 推理。"""


MIN_FREE_VRAM = 3 * 1024**3


def free_vram() -> int:
    free = torch.cuda.mem_get_info()[0]
    # Windows 上驱动和 CUDA 有时会报告不同的可用量，按同一块显卡的较小值决定。
    if os.name == "nt" and free >= MIN_FREE_VRAM:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-")
        smi = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if len(uuid) == 36 and smi.is_file():
            try:
                available = subprocess.check_output(
                    [
                        str(smi),
                        f"--id=GPU-{uuid}",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                free = min(free, int(available.strip()) * 1024**2)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    return free


@contextmanager
def limited_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(min(previous, 6))
        yield
    finally:
        torch.set_num_threads(previous)


def run_on_device(
    infer: Callable[[str], T], cpu_only: bool, label: str, on_stage: Callable[[str], None] | None
) -> T:
    """每个模型独立决策。切换设备时只重算出错的阶段。"""

    def run(device):
        if on_stage:
            on_stage(f"{label} · {device.upper()}")
        return infer(device)

    if cpu_only or not torch.cuda.is_available():
        return run("cpu")
    try:
        torch.cuda.empty_cache()
        if free_vram() >= MIN_FREE_VRAM:
            return run("cuda")
        logger.info("%s可用显存低于 3 GiB，改用 CPU", label)
    except (torch.cuda.OutOfMemoryError, CudaProviderError) as exc:
        logger.warning("%s切换到 CPU，%s", label, exc)
    except RuntimeError as exc:
        if not any(
            code in str(exc).lower()
            for code in (
                "cuda out of memory",
                "cuda error: out of memory",
                "cudnn_status_alloc_failed",
                "cublas_status_alloc_failed",
            )
        ):
            raise
        logger.warning("%s显存分配失败，改用 CPU", label)
    finally:
        torch.cuda.empty_cache()
    # 在异常栈释放后再开始 CPU 重试，避免保留失败的模型和中间张量。
    return run("cpu")
