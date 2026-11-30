"""Распознавание на GPU Apple Silicon: Parakeet TDT на MLX (parakeet-mlx) за тем же интерфейсом, что у
sherpa_onnx.OfflineRecognizer, который нужен asr.py: create_stream(), accept_waveform(), decode_streams(),
result.tokens (куски словаря, ▁ — пробел) и result.timestamps (начало токена, секунды от начала куска).

Веса fp32: на M4 Max fp32 не медленнее bf16, а текст ближе к исходной модели. Модель качается с Hugging Face
в кэш audio2text (models/hf) один раз."""

import importlib.util
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .media import SR
from .models import cache_dir

FILES = ("config.json", "model.safetensors")
CACHE_MB = 512  # предел кэша буферов MLX


def available() -> bool:
    """GPU-путь возможен: macOS на Apple Silicon и parakeet-mlx установлен."""
    if sys.platform != "darwin" or platform.machine() != "arm64" or importlib.util.find_spec("parakeet_mlx") is None:
        return False
    try:
        import mlx.core  # noqa: F401  — пакет может стоять, а Metal не подняться
    except Exception:
        return False
    return True


class NotCached(Exception):
    """ensure(log=None): модели нет в кэше, а качать не велено."""


class _Stream:
    def __init__(self):
        self.wave = np.zeros(0, np.float32)
        self.result = None

    def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
        if sr != SR:
            raise ValueError(f"sample rate {sr}, expected {SR}")
        self.wave = np.concatenate([self.wave, np.asarray(samples, np.float32)])


class Recognizer:
    """Обёртка модели parakeet-mlx: декодирует каждый поток отдельно (batch 1, как sherpa в asr.py), greedy."""

    def __init__(self, model):
        self.model = model

    def create_stream(self) -> _Stream:
        return _Stream()

    def decode_streams(self, streams: list[_Stream]) -> None:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        cfg = self.model.preprocessor_config
        for st in streams:
            toks = []
            if len(st.wave) >= cfg.hop_length:  # короче одного кадра мел-спектр не строится
                mel = get_logmel(mx.array(st.wave), cfg)  # float32: get_logmel на bf16 ломается
                toks = self.model.generate(mel)[0].tokens
            st.result = SimpleNamespace(tokens=[self.model.vocabulary[t.id] for t in toks],
                                        timestamps=[t.start for t in toks])


def ensure(repo: str, log=print) -> Path:
    """Папка с файлами модели repo (Hugging Face) в кэше audio2text; нет — качаются, перед этим одна строка
    в log. Есть в кэше — сеть не нужна. log=None: не качать, а поднять NotCached."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from .models import MLX_REVISIONS

    cache = cache_dir() / "hf"

    def fetch(offline: bool) -> Path:
        paths = [hf_hub_download(repo, f, revision=MLX_REVISIONS.get(repo), cache_dir=cache,
                                 local_files_only=offline) for f in FILES]
        return Path(paths[0]).parent

    try:
        return fetch(offline=True)
    except LocalEntryNotFoundError:  # нет в кэше (или кэш неполный): качаем; прочие ошибки — наружу
        if log is None:
            raise NotCached(repo)
    log(f"downloading models: {repo} (GPU), one time only")
    try:
        return fetch(offline=False)
    except Exception as e:
        raise SystemExit(f"cannot download model: {repo}: {e}")


def load_recognizer(folder: Path) -> Recognizer:
    """Модель из папки (ensure) в память GPU."""
    import mlx.core as mx
    from parakeet_mlx import from_pretrained

    # куски VAD разной длины: без предела кэш буферов MLX растёт до ~17 ГБ на 9 минутах записи (пик рабочей
    # памяти ~3.9 ГБ); с пределом CACHE_MB скорость на замере та же
    mx.set_cache_limit(CACHE_MB << 20)
    rec = Recognizer(from_pretrained(str(folder), dtype=mx.float32))
    st = rec.create_stream()  # прогрев: сбой Metal виден здесь, при загрузке, а не посреди файла
    st.accept_waveform(SR, np.zeros(SR, np.float32))
    rec.decode_streams([st])
    return rec
