"""Загрузка и кэш моделей (sha256, докачка, атомарная запись)."""

import hashlib
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import platformdirs

TIMEOUT = 30
RETRIES = 3
RETRY_DELAY = 1.0
_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str
    size: int
    files: tuple[str, ...]
    archive: bool


ASR = Model(
    name="parakeet-tdt-0.6b-v3-int8",
    url=f"{_BASE}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    sha256="1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
    size=487211443,
    files=("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"),
    archive=True,
)

ASR_V2 = Model(
    name="parakeet-tdt-0.6b-v2-int8",
    url=f"{_BASE}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    sha256="6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714",
    size=482440461,
    files=("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"),
    archive=True,
)

ASR_MODELS = {"parakeet-tdt-0.6b-v3": ASR, "parakeet-tdt-0.6b-v2": ASR_V2}
ASR_DEFAULT = "parakeet-tdt-0.6b-v3"
# те же модели для GPU Apple Silicon (MLX, веса Hugging Face): имя из ASR_MODELS -> репозиторий
MLX_REPOS = {"parakeet-tdt-0.6b-v3": "mlx-community/parakeet-tdt-0.6b-v3",
             "parakeet-tdt-0.6b-v2": "mlx-community/parakeet-tdt-0.6b-v2"}
# коммиты репозиториев MLX: веса не меняются молча, если репозиторий обновят
MLX_REVISIONS = {"mlx-community/parakeet-tdt-0.6b-v3": "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15",
                 "mlx-community/parakeet-tdt-0.6b-v2": "8ae155301e23d820d82aa60d24817c900e69e487"}
AUTO_GPU_MIN_RAM = 16 << 30  # auto выбирает GPU только при такой памяти: модели fp32 нужно ~4 ГБ общей памяти
DEVICES = ("auto", "cpu", "gpu")
GPU_SUFFIX = ", GPU"  # к метке модели в строке «Транскрипт»
MLX_FILES = ("config.json", "model.safetensors")  # своя модель для GPU: папка в формате parakeet-mlx

VAD = Model(
    name="silero-vad",
    url=f"{_BASE}/asr-models/silero_vad.onnx",
    sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
    size=643854,
    files=("silero_vad.onnx",),
    archive=False,
)

SPEAKER = Model(
    name="nemo-titanet-small",
    url=f"{_BASE}/speaker-recongition-models/nemo_en_titanet_small.onnx",
    sha256="ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
    size=40257283,
    files=("nemo_en_titanet_small.onnx",),
    archive=False,
)


@dataclass(frozen=True)
class AsrChoice:
    """Выбранная модель распознавания: model — качать (из списка), folder — готовая папка пользователя,
    mlx — модель для GPU: репозиторий Hugging Face (str) или папка MLX-модели пользователя (Path), тогда model не
    качается; strict — GPU задан явно (--device gpu) или другой модели нет: сбой GPU — ошибка, а не переход на cpu.
    mlx_folder — MLX-модель в папке пользователя (до выбора устройства, см. resolve_asr)."""
    label: str
    model: Model | None = None
    folder: Path | None = None
    mlx: str | Path | None = None
    strict: bool = False
    mlx_folder: Path | None = None


def cpu_choice(choice: AsrChoice) -> AsrChoice:
    """Та же модель на cpu (ONNX int8): запасной путь, когда GPU не загрузился."""
    return AsrChoice(choice.label.removesuffix(GPU_SUFFIX), model=choice.model, folder=choice.folder)


def mlx_files(folder: Path) -> Path | None:
    """Папка MLX-модели (parakeet-mlx: MLX_FILES) — сама folder или её подпапка mlx; нет — None."""
    for f in (folder, folder / "mlx"):
        if all((f / n).is_file() for n in MLX_FILES):
            return f
    return None


def asr_files(folder: Path) -> tuple[Path, Path, Path, Path]:
    """encoder, decoder, joiner, tokens в папке модели; для каждой роли .int8.onnx приоритетнее .onnx."""
    found, missing = [], []
    for role in ("encoder", "decoder", "joiner"):
        for name in (f"{role}.int8.onnx", f"{role}.onnx"):
            if (folder / name).is_file():
                found.append(folder / name)
                break
        else:
            missing.append(f"{role}.onnx (or {role}.int8.onnx)")
    if not (folder / "tokens.txt").is_file():
        missing.append("tokens.txt")
    if missing:
        raise SystemExit(f"model folder {folder} lacks files: {', '.join(missing)}")
    return found[0], found[1], found[2], folder / "tokens.txt"


def resolve_asr(spec: str | None, device: str = "cpu") -> AsrChoice:
    """--model: существующая папка, иначе имя из ASR_MODELS; None — модель по умолчанию. device из DEVICES:
    gpu — MLX на Apple Silicon, auto — gpu, если возможно, иначе cpu. На GPU идут модели из списка и папка с
    MLX-моделью; ONNX-модель папки — только cpu. Папка только с MLX-моделью — только GPU (без перехода на cpu)."""
    choice = _resolve_asr(spec)
    local = choice.mlx_folder
    gpu_only = local is not None and choice.folder is None
    mlx = local or (None if choice.folder else MLX_REPOS[choice.label])
    if device == "cpu":
        if gpu_only:
            raise SystemExit(f"model folder {local} holds an MLX model: it runs only on gpu, not with --device cpu")
        return choice
    from .asr_mlx import available  # лениво: asr_mlx импортирует этот модуль
    if not available():
        if device == "gpu":
            raise SystemExit("--device gpu needs a Mac with Apple Silicon and the parakeet-mlx package")
        if gpu_only:
            raise SystemExit(f"model folder {local} holds an MLX model: it needs a Mac with Apple Silicon "
                             "and the parakeet-mlx package")
        return choice
    if mlx is None:
        if device == "gpu":
            raise SystemExit("--device gpu works only with the built-in models or an MLX model folder; "
                             "an ONNX model folder runs on cpu")
        return choice
    if device == "auto" and not gpu_only and _ram() < AUTO_GPU_MIN_RAM:
        return choice
    return AsrChoice(choice.label + GPU_SUFFIX, model=choice.model, folder=choice.folder, mlx=mlx,
                     strict=device == "gpu" or gpu_only)


def _ram() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def _resolve_asr(spec: str | None) -> AsrChoice:
    if spec is None:
        return AsrChoice(ASR_DEFAULT, model=ASR_MODELS[ASR_DEFAULT])
    folder = Path(spec).expanduser()
    if spec and folder.is_dir():  # Path("") — это ".": пустое имя не считается папкой
        name = folder.resolve().name
        if name == "mlx" and mlx_files(folder) == folder:  # указана подпапка mlx: метка — имя модели над ней
            name = folder.resolve().parent.name
        label, local = name or str(folder), mlx_files(folder)
        try:
            asr_files(folder)
        except SystemExit as e:
            if local is None:
                raise SystemExit(f"{e.code}; or {' and '.join(MLX_FILES)} of an MLX model")
            return AsrChoice(label, mlx_folder=local)
        return AsrChoice(label, folder=folder, mlx_folder=local)
    if "/" in spec or "\\" in spec or spec.startswith(("~", ".")):
        raise SystemExit(f"model folder not found: {spec}")
    if spec in ASR_MODELS:
        return AsrChoice(spec, model=ASR_MODELS[spec])
    raise SystemExit(f"model not found: {spec}; available: {', '.join(ASR_MODELS)}; "
                     "or a path to a model folder")


def cache_root() -> Path:
    """Корень кэша (модели и рабочие папки); AUDIO2TEXT_CACHE переопределяет папку пользователя."""
    return Path(os.environ.get("AUDIO2TEXT_CACHE") or platformdirs.user_cache_dir("audio2text"))


def cache_dir() -> Path:
    return cache_root() / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _progress(done: int, total: int) -> None:
    sys.stderr.write(f"\r  {done / 1e6:.0f} MB of {total / 1e6:.0f} MB")
    sys.stderr.flush()


def _fetch(url: str, part: Path, total: int) -> None:
    """Качает url в part, докачивая с позиции, где остановились."""
    last: Exception | None = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(RETRY_DELAY * attempt)
        have = part.stat().st_size if part.exists() else 0
        if total and have == total:
            return
        if total and have > total:
            part.unlink()
            have = 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                if have and resp.status != 206:
                    have = 0  # сервер не умеет Range: начинаем заново
                with part.open("ab" if have else "wb") as f:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        _progress(have, total)
            sys.stderr.write("\n")
            if total and have < total:
                raise OSError("connection dropped")
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():
                part.unlink()  # битый .part: начнём сначала
            last = e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
    reason = getattr(last, "reason", last)
    if str(last) == "connection dropped":
        raise SystemExit(
            f"download interrupted: {url}: connection dropped; "
            "run again to resume")
    if isinstance(last, urllib.error.HTTPError):
        raise SystemExit(f"cannot download model: {url}: HTTP {last.code}")
    raise SystemExit(f"no network or server unreachable: {url}: {reason}")


def _extract(archive: Path, dest: Path, files: tuple[str, ...]) -> None:
    """Достаёт files из архива прямо в dest, отбрасывая верхнюю папку."""
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with tarfile.open(archive) as tar:
            for member in tar:
                parts = member.name.split("/", 1)
                rel = parts[1] if len(parts) == 2 else parts[0]
                if member.isfile() and rel in files:
                    member.name = rel
                    tar.extract(member, tmp, filter="data")
        missing = [f for f in files if not (tmp / f).is_file()]
        if missing:
            raise SystemExit(f"model archive lacks files: {', '.join(missing)}")
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            os.replace(tmp / f, dest / f)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _present(model: Model, cache: Path | None) -> bool:
    folder = (cache or cache_dir()) / model.name
    return all((folder / f).is_file() for f in model.files)


def _size_text(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def ensure_all(models_list: list[Model], cache: Path | None = None, log=print) -> list[Path]:
    """Папки всех моделей; перед первой загрузкой один раз пишет общий размер недостающих."""
    missing = sum(m.size for m in models_list if not _present(m, cache))
    if missing:
        log(f"downloading models: {_size_text(missing)}, one time only")
    return [ensure(m, cache, log=lambda *_: None) for m in models_list]


def ensure(model: Model, cache: Path | None = None, log=print) -> Path:
    """Папка с файлами модели; качает, если их нет."""
    folder = (cache or cache_dir()) / model.name
    if _present(model, cache):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    log(f"downloading models: {_size_text(model.size)}, one time only")
    fname = Path(urlparse(model.url).path).name
    final = folder / fname
    part = folder / (fname + ".part")
    _fetch(model.url, part, model.size)
    if _sha256(part) != model.sha256:
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"model checksum mismatch: {model.url}; run again")
    if model.archive:
        try:
            _extract(part, folder, model.files)
        finally:
            part.unlink(missing_ok=True)
    else:
        os.replace(part, final)
        if fname not in model.files:
            raise SystemExit(f"bad model description: {model.name}")
    return folder
