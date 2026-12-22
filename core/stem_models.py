"""分轨所需的公开权重。只下载本次任务需要的模型，校验通过后才加载。"""

import hashlib
from pathlib import Path
import tempfile
import time


BASE = "955717e8-8726e21a.th"
SIX = "5c90dfd2-34c22ccb.th"
DRUMS = "49469ca8.th"
KARAOKE = "kara2.onnx"
# 顺序及各子模型对应的声部来自 Demucs 的 htdemucs_ft.yaml。
FINE_TUNED = {
    "drums": "f7e0c4bc-ba3fe64a.th", "bass": "d12395a8-e57c48e6.th",
    "other": "92cfc3b6-ef3bcb9c.th", "vocals": "04573f0d-f3cf25b2.th",
}
HASHES = {
    BASE: "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
    SIX: "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
    FINE_TUNED["drums"]: "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066",
    FINE_TUNED["bass"]: "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6",
    FINE_TUNED["other"]: "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2",
    FINE_TUNED["vocals"]: "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
    DRUMS: "aefaa8543c9b9c75e22f5f32b53ab86dfe416457849af1383ff1aef83401423f",
    KARAOKE: "f90e997ad60af6bf25bac77ad02f5e127a564d363a2b60ecb41100cd83e4ba12",
}
URLS = {
    DRUMS: "https://huggingface.co/vincewin/drumsep/resolve/main/49469ca8.th",
    KARAOKE: "https://huggingface.co/musetric/uvr-mdxnet-kara2-onnx/resolve/"
             "9e1bce0c9908b395ad59137c2c420501aaed11ed/kara2.onnx",
}


def ensure_weight(models_dir, name, progress=None):
    expected = HASHES[name]
    path = Path(models_dir) / "demucs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"分轨模型校验失败，请重新下载 {name}")
        return path

    import requests
    url = URLS.get(name, "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + name)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                download = Path(tmp) / name
                digest = hashlib.sha256()
                with requests.get(url, stream=True, timeout=(20, 60)) as response, download.open("wb") as f:
                    response.raise_for_status()
                    size = int(response.headers.get("Content-Length") or 0)
                    for block in response.iter_content(1024 * 1024):
                        f.write(block)
                        digest.update(block)
                        if progress:
                            progress(min(1, f.tell() / size) if size else 0)
                if digest.hexdigest() != expected:
                    raise ValueError(f"下载的分轨模型校验失败：{name}")
                download.replace(path)
            return path
        except requests.RequestException as exc:
            if attempt == 2:
                raise ValueError(f"下载分轨模型失败，请检查网络后重试：{name}") from exc
            time.sleep(1)
