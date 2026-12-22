"""供 LRC 听写和独立分轨共用的 Demucs 推理。"""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from subprocess import SubprocessError

import numpy as np
import torch

from .audio_tracks import FAST, STANDARD, HIGH, TWO_STEMS, FOUR_STEMS, LABELS, resolve_selection
from .stem_models import BASE as WEIGHTS, SIX, FINE_TUNED, ensure_weight
from .stem_refinement import VOICES, DRUM_NAMES, CudaProviderError, split_drums, split_voices


OVERLAP = {FAST: 0.10, STANDARD: 0.25, HIGH: 0.50}
MIN_FREE_VRAM = 3 * 1024**3


def _free_vram():
    free = torch.cuda.mem_get_info()[0]
    # Windows 上驱动和 CUDA 有时会报告不同的可用量，按同一块显卡的较小值决定。
    if os.name == "nt" and free >= MIN_FREE_VRAM:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-")
        smi = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if len(uuid) == 36 and smi.is_file():
            try:
                available = subprocess.check_output([
                    str(smi), f"--id=GPU-{uuid}", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                ], timeout=3, creationflags=subprocess.CREATE_NO_WINDOW)
                free = min(free, int(available.strip()) * 1024**2)
            except (OSError, SubprocessError, ValueError):
                pass
    return free


@contextmanager
def _limited_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(min(previous, 6))
        yield
    finally:
        torch.set_num_threads(previous)


def _model_dir(models_dir, name=WEIGHTS, progress=None):
    return ensure_weight(models_dir, name, progress).parent


def _separate(samples, repo, device, progress, *, name, overlap, shifts):
    from demucs.api import Separator

    def callback(info):
        if info["state"] == "start":
            fraction = min(1, info["segment_offset"] / samples.shape[-1])
            progress((info["shift_idx"] + fraction) / max(1, shifts))

    # CPU 持有整首音频和结果，GPU 每次只处理一块。
    separator = Separator(model=name.split("-")[0], repo=repo, shifts=shifts, split=True,
                          overlap=overlap, device=device, jobs=0, callback=callback)
    _, stems = separator.separate_tensor(samples, sr=44100)
    return stems


def _run_on_device(infer, cpu_only, label, on_stage):
    """每个模型独立决策。切换设备时只重算出错的阶段。"""
    def run(device):
        if on_stage:
            on_stage(f"{label} · {device.upper()}")
        return infer(device)

    if cpu_only or not torch.cuda.is_available():
        return run("cpu")
    try:
        torch.cuda.empty_cache()
        if _free_vram() >= MIN_FREE_VRAM:
            return run("cuda")
        print(f"[分轨] {label}可用显存低于 3 GiB，改用 CPU")
    except (torch.cuda.OutOfMemoryError, CudaProviderError) as exc:
        print(f"[分轨] {label}切换到 CPU：{exc}")
    except RuntimeError as exc:
        if not any(code in str(exc).lower() for code in (
            "cuda out of memory", "cuda error: out of memory",
            "cudnn_status_alloc_failed", "cublas_status_alloc_failed",
        )):
            raise
        print(f"[分轨] {label}显存分配失败，改用 CPU")
    finally:
        torch.cuda.empty_cache()
    # 在异常栈释放后再开始 CPU 重试，避免保留失败的模型和中间张量。
    return run("cpu")


def _run_model(samples, models_dir, name, cpu_only, quality, progress, on_stage):
    repo = _model_dir(models_dir, name, lambda f: progress(0.05 * f))
    shifts = 2 if quality == HIGH and name == SIX else 0

    def infer(target):
        print(f"[Demucs] {name} · {quality} · {target}")
        return _separate(samples, repo, target, lambda f: progress(0.05 + 0.95 * f),
                         name=name, overlap=OVERLAP[quality], shifts=shifts)

    progress(0.05)
    return _run_on_device(infer, cpu_only, "分离基础音轨", on_stage)


def _separate_tracks(media_path, models_dir, progress, cpu_only=False, *,
                     quality=STANDARD, six=False, on_stage=None):
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(media_path), "-vn",
        "-ac", "2", "-ar", "44100", "-f", "f32le", "pipe:1",
    ])
    samples = torch.from_numpy(np.frombuffer(pcm, dtype="<f4").reshape(-1, 2).T.copy())
    del pcm
    if samples.shape[-1] < 2:
        raise ValueError("音轨为空或过短")

    # 拆开 HTDemucs FT 的四个专用模型，避免同时驻留显存。
    models = FINE_TUNED if quality == HIGH and not six else {None: SIX if six else WEIGHTS}
    stems = {}
    last = 0.0
    for i, (key, name) in enumerate(models.items()):
        def report(fraction):
            nonlocal last
            last = max(last, (i + fraction) / len(models))
            if progress:
                progress(last)

        if on_stage:
            on_stage(f"准备分轨模型 {i + 1}/{len(models)}")
        report(0)
        result = _run_model(samples, models_dir, name, cpu_only, quality, report, on_stage)
        if key is None:
            stems = result
        else:
            # 不保留其余三轨所占的底层存储。
            stems[key] = result[key].clone()
        del result
        report(1)

    for name, track in stems.items():
        if track.shape != samples.shape or not torch.isfinite(track).all():
            raise ValueError(f"分离音轨异常：{name}")
    return stems


def _write_tracks(tracks, directory, progress):
    # 超出满刻度时所有选中轨道一起衰减，保持相对电平。
    peak = max(1.0, *(track.abs().max().item() for track in tracks.values()))
    for i, (name, track) in enumerate(tracks.items()):
        progress(i / len(tracks))
        path = Path(directory) / f"{LABELS[name]}.wav"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "f32le", "-ar", "44100",
            "-ac", "2", "-i", "pipe:0", "-c:a", "pcm_s24le", "-rf64", "auto", str(path),
        ], input=(track.T / peak).contiguous().numpy().tobytes(), check=True)


@_limited_threads()
def export_stems(media_path, directory, models_dir, four_stems=False, cpu_only=False, progress=None,
                 *, mode=None, selected=None, quality=STANDARD, on_stage=None):
    """按实际启用的模型分配进度，仅计算用户需要的二级声部。"""
    mode = mode or (FOUR_STEMS if four_stems else TWO_STEMS)
    selected = resolve_selection(mode, selected)
    refinements = []
    if set(selected).intersection(VOICES):
        refinements.append(("vocals", "细分主唱与和声", split_voices))
    if set(selected).intersection(DRUM_NAMES.values()):
        refinements.append(("drums", "细分鼓组", split_drums))

    def stage(label, start, width):
        last = 0.0
        if on_stage:
            on_stage(label)

        def update(fraction):
            nonlocal last
            last = max(last, min(1.0, fraction))
            if progress:
                progress(start + width * last)

        update(0)
        return update

    step = 0.9 / (1 + len(refinements))
    report = stage("读取音频", 0, step)
    stems = _separate_tracks(media_path, models_dir, report, cpu_only, quality=quality,
                             six=mode not in (TWO_STEMS, FOUR_STEMS), on_stage=on_stage)
    if mode == TWO_STEMS:
        stems["accompaniment"] = stems["drums"] + stems["bass"] + stems["other"]
    for i, (source, label, split) in enumerate(refinements, 1):
        report = stage(label, i * step, step)

        def refine(device):
            report(0)
            return split(stems[source], models_dir, OVERLAP[quality], report, device=device)

        parts = _run_on_device(refine, cpu_only, label, on_stage)
        for key, track in parts.items():
            if track.shape != stems[source].shape or not torch.isfinite(track).all():
                raise ValueError(f"分离音轨异常：{LABELS[key]}")
            if key in selected:
                stems[key] = track
        del parts
    tracks = {key: stems[key] for key in selected}
    del stems
    _write_tracks(tracks, directory, stage(f"导出 {len(tracks)} 轨 WAV", 0.9, 0.1))


@_limited_threads()
def extract_vocals(media_path, output_path, models_dir, progress=None):
    stems = _separate_tracks(media_path, models_dir, progress)
    vocals = stems["vocals"].mean(dim=0)
    del stems
    if vocals.abs().max() < 1e-6:
        raise ValueError("人声分离异常，请关闭人声分离后检查原音轨")
    vocals = vocals * (0.95 / vocals.abs().max())
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", "44100",
        "-ac", "1", "-i", "pipe:0", "-ar", "16000", "-acodec", "pcm_s16le", str(output_path),
    ], input=vocals.numpy().tobytes(), check=True)
    return output_path
