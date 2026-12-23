"""人声、鼓组的二次分离。整轨保留在内存，按块交给选定的设备。"""

import torch

from .compute import CudaProviderError
from .stem_models import DRUMS, KARAOKE, ensure_weight

VOICES = ("lead", "backing")
DRUM_NAMES = {"bombo": "kick", "redoblante": "snare", "platillos": "cymbals", "toms": "toms"}


def _kara_session(path, device):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(6, torch.get_num_threads())
    opts.inter_op_num_threads = 1
    if device == "cpu":
        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    provider = "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise CudaProviderError("当前 ONNX Runtime 未提供 CUDA")
    # 限制 ORT 的显存池，并避免卷积算法搜索瞬时占用过多显存。
    options = {
        "device_id": torch.cuda.current_device(),
        "gpu_mem_limit": 2 * 1024**3,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
    }
    try:
        session = ort.InferenceSession(
            str(path), sess_options=opts, providers=[(provider, options), "CPUExecutionProvider"]
        )
    except Exception as exc:
        raise CudaProviderError(f"CUDA 会话初始化失败：{exc}") from exc
    if provider not in session.get_providers():
        raise CudaProviderError("CUDA 执行器未加载")
    # 禁用 ORT 内部的静默重试，由外层统一释放显存和切换进度标签。
    session.disable_fallback()
    return session


def _kara_chunk(session, chunk, window):
    # KARA 2 的输入顺序为左实、左虚、右实、右虚，每块 256 帧。
    spectrum = torch.stft(chunk, 5120, hop_length=1024, window=window, return_complex=True)
    spectrum[:, :3] = 0
    planes = torch.view_as_real(spectrum[:, :2048]).permute(0, 3, 1, 2)
    data = planes.contiguous().view(1, 4, 2048, 256).numpy()
    try:
        result = session.run(["output"], {"input": data})[0]
    except Exception as exc:
        if "CUDAExecutionProvider" not in session.get_providers():
            raise
        raise CudaProviderError(f"人声分块推理失败：{exc}") from exc
    planes = torch.from_numpy(result).view(2, 2, 2048, 256).permute(0, 2, 3, 1)
    estimate = torch.view_as_complex(planes.contiguous())
    spectrum.zero_()
    spectrum[:, :2048] = estimate
    return torch.istft(spectrum, 5120, hop_length=1024, window=window, length=chunk.shape[-1])


def split_voices(vocals, models_dir, overlap, progress, *, device="cpu"):
    peak = vocals.abs().max().item()
    if peak < 1e-7:
        progress(1)
        return {"lead": vocals, "backing": torch.zeros_like(vocals)}
    path = ensure_weight(models_dir, KARAOKE, lambda f: progress(0.05 * f))
    session = _kara_session(path, device)
    size, guard = 255 * 1024, 5120 // 2
    span = size - 2 * guard
    stride = int(span * (1 - overlap))
    window = torch.hann_window(5120)
    # 每块两侧留出半个 FFT 窗，去掉边界后交叠相加，首尾权重保持非零。
    taper = torch.bartlett_window(span + 2, periodic=False)[1:-1]
    length = vocals.shape[-1]
    backing = torch.zeros_like(vocals)
    weights = torch.zeros(length)
    for start in range(0, length, stride):
        progress(0.05 + 0.95 * start / length)
        left = start - guard
        a, b = max(0, left), min(length, left + size)
        chunk = torch.zeros(2, size)
        chunk[:, a - left : b - left] = vocals[:, a:b] / peak
        result = _kara_chunk(session, chunk, window)
        end = min(length, start + span)
        count = end - start
        backing[:, start:end] += result[:, guard : guard + count] * taper[:count]
        weights[start:end] += taper[:count]
        if end == length:
            break
    # 对和声应用同一补偿系数，再取差得到主唱，确保两轨相加回到原人声。
    backing.div_(weights).mul_(peak * 1.065)
    progress(1)
    return {"lead": vocals - backing, "backing": backing}


def split_drums(drums, models_dir, overlap, progress, *, device="cpu"):
    from demucs.apply import apply_model
    from demucs.hdemucs import HDemucs
    from demucs.states import load_model

    path = ensure_weight(models_dir, DRUMS, lambda f: progress(0.05 * f))
    with torch.serialization.safe_globals([HDemucs]):
        package = torch.load(path, map_location="cpu", weights_only=True)
    if package["klass"] is not HDemucs or "__quantized" in package["state"]:
        raise ValueError("不支持的鼓组模型格式")
    model = load_model(package).eval()
    del package
    if set(model.sources) != set(DRUM_NAMES) or model.samplerate != 44100 or model.audio_channels != 2:
        raise ValueError("鼓组模型声部或采样率不匹配")

    def callback(info):
        if info["state"] == "start":
            progress(0.05 + 0.95 * info["segment_offset"] / drums.shape[-1])

    ref = drums.mean(dim=0)
    mean, std = ref.mean(), ref.std(unbiased=False) + 1e-8
    out = apply_model(
        model,
        ((drums - mean) / std)[None],
        shifts=0,
        split=True,
        segment=8,
        overlap=overlap,
        device=device,
        num_workers=0,
        callback=callback,
    )[0]
    out.mul_(std).add_(mean / len(model.sources))
    progress(1)
    return {DRUM_NAMES[k]: track for k, track in zip(model.sources, out)}
