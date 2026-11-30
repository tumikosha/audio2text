import hashlib
import io
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from audio2text import models
from audio2text.models import Model, ensure


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(models, "RETRY_DELAY", 0)


class Server:
    def __init__(self, data: bytes, truncate: str | None = None):
        self.data = data
        self.truncate = truncate  # None | "first" | "always"
        self.requests: list[str | None] = []  # значения заголовка Range
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                outer.requests.append(rng)
                body, code = outer.data, 200
                if rng:
                    start = int(rng.split("=")[1].rstrip("-"))
                    body, code = outer.data[start:], 206
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if outer.truncate == "always" or (
                        outer.truncate == "first" and len(outer.requests) == 1):
                    body = body[: len(body) // 2]
                    self.close_connection = True
                self.wfile.write(body)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/m.bin"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def serve():
    servers = []

    def make(data: bytes, truncate: str | None = None) -> Server:
        s = Server(data, truncate)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def _model(url: str, data: bytes, **kw) -> Model:
    return Model(name="m", url=url, sha256=hashlib.sha256(data).hexdigest(),
                 size=len(data), files=kw.get("files", ("m.bin",)),
                 archive=kw.get("archive", False))


def test_ensure_downloads_and_verifies(tmp_path: Path, serve):
    data = b"x" * 5000
    s = serve(data)
    m = _model(s.url, data)
    logs = []
    folder = ensure(m, tmp_path, log=logs.append)
    assert (folder / "m.bin").read_bytes() == data
    assert logs and "downloading models" in logs[0]
    n = len(s.requests)
    ensure(m, tmp_path, log=logs.append)
    assert len(s.requests) == n


def test_ensure_all_one_message_then_downloads(tmp_path: Path, serve):
    a, b = b"a" * 3000, b"b" * 2000
    ma, mb = _model(serve(a).url, a), _model(serve(b).url, b)
    ma, mb = Model(**{**ma.__dict__, "name": "ma"}), Model(**{**mb.__dict__, "name": "mb"})
    logs = []
    folders = models.ensure_all([ma, mb], tmp_path, log=logs.append)
    assert folders == [tmp_path / "ma", tmp_path / "mb"]
    assert (folders[0] / "m.bin").read_bytes() == a and (folders[1] / "m.bin").read_bytes() == b
    assert len(logs) == 1 and logs[0].startswith("downloading models: ")
    logs.clear()
    assert models.ensure_all([ma, mb], tmp_path, log=logs.append) == folders
    assert logs == []


def test_ensure_all_sums_only_missing(tmp_path: Path, monkeypatch):
    logs = []
    monkeypatch.setattr(models, "ensure", lambda m, cache=None, log=print: tmp_path / m.name)
    big = Model(name="a", url="u", sha256="", size=1_500_000_000, files=("x",), archive=False)
    small = Model(name="b", url="u", sha256="", size=40_257_283, files=("x",), archive=False)
    cached = Model(name="c", url="u", sha256="", size=9_000_000_000, files=("x",), archive=False)
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "x").write_bytes(b"")
    models.ensure_all([big, small, cached], tmp_path, log=logs.append)
    assert logs == ["downloading models: 1.5 GB, one time only"]
    logs.clear()
    models.ensure_all([small, cached], tmp_path, log=logs.append)
    assert logs == ["downloading models: 40 MB, one time only"]


def test_ensure_bad_sha_rejected(tmp_path: Path, serve):
    s = serve(b"other bytes!")
    m = _model(s.url, b"expected")
    m = Model(m.name, m.url, m.sha256, 12, m.files, False)
    with pytest.raises(SystemExit) as e:
        ensure(m, tmp_path, log=lambda *_: None)
    assert "checksum mismatch" in str(e.value)
    assert not (tmp_path / "m" / "m.bin").exists()


def test_ensure_resumes_partial(tmp_path: Path, serve):
    data = bytes(range(256)) * 20
    s = serve(data)
    m = _model(s.url, data)
    half = len(data) // 2
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "m.bin.part").write_bytes(data[:half])
    ensure(m, tmp_path, log=lambda *_: None)
    assert s.requests == [f"bytes={half}-"]
    assert (folder / "m.bin").read_bytes() == data


def test_ensure_offline_message(tmp_path: Path):
    url = "http://127.0.0.1:1/m.bin"
    m = Model("m", url, "0" * 64, 10, ("m.bin",), False)
    with pytest.raises(SystemExit) as e:
        ensure(m, tmp_path, log=lambda *_: None)
    assert "no network" in str(e.value) and url in str(e.value)


def test_ensure_archive_extracted(tmp_path: Path, serve):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, body in (("top/a.txt", b"aaa"), ("top/b.onnx", b"bbb"),
                           ("top/extra/c.wav", b"ccc")):
            ti = tarfile.TarInfo(name)
            ti.size = len(body)
            tar.addfile(ti, io.BytesIO(body))
    data = buf.getvalue()
    s = serve(data)
    m = _model(s.url, data, files=("a.txt", "b.onnx"), archive=True)
    folder = ensure(m, tmp_path, log=lambda *_: None)
    assert (folder / "a.txt").read_bytes() == b"aaa"
    assert (folder / "b.onnx").read_bytes() == b"bbb"
    assert not (folder / "m.bin").exists() and not (folder / "m.bin.part").exists()


def test_ensure_resumes_after_truncated_body(tmp_path: Path, serve):
    data = bytes(range(256)) * 400
    s = serve(data, truncate="first")
    m = _model(s.url, data)
    folder = ensure(m, tmp_path, log=lambda *_: None)
    assert (folder / "m.bin").read_bytes() == data
    assert s.requests[0] is None and s.requests[1].startswith("bytes=")


def test_ensure_truncated_always_keeps_part(tmp_path: Path, serve):
    data = bytes(range(256)) * 400
    s = serve(data, truncate="always")
    m = _model(s.url, data)
    with pytest.raises(SystemExit) as e:
        ensure(m, tmp_path, log=lambda *_: None)
    assert "interrupted" in str(e.value)
    part = tmp_path / "m" / "m.bin.part"
    assert part.exists() and 0 < part.stat().st_size < len(data)


def test_cache_env_override(tmp_path: Path, monkeypatch):
    from audio2text import cli

    monkeypatch.setenv("AUDIO2TEXT_CACHE", str(tmp_path / "c"))
    assert models.cache_dir() == tmp_path / "c" / "models"
    assert cli.work_root() == tmp_path / "c" / "work"
    monkeypatch.delenv("AUDIO2TEXT_CACHE")
    assert models.cache_dir().name == "models" and "audio2text" in str(models.cache_dir())


def _touch(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(b"")
    return folder


def test_asr_files_int8(tmp_path: Path):
    d = _touch(tmp_path / "m", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt",
               "encoder.onnx")
    assert [p.name for p in models.asr_files(d)] == [
        "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]


def test_asr_files_plain_and_mixed(tmp_path: Path):
    d = _touch(tmp_path / "m", "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
    assert [p.name for p in models.asr_files(d)] == ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]
    _touch(d, "decoder.int8.onnx")
    assert [p.name for p in models.asr_files(d)] == [
        "encoder.onnx", "decoder.int8.onnx", "joiner.onnx", "tokens.txt"]


def test_resolve_asr_folder_missing_joiner(tmp_path: Path):
    d = _touch(tmp_path / "m", "encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")
    with pytest.raises(SystemExit) as e:
        models.resolve_asr(str(d))
    assert str(e.value) == (f"model folder {d} lacks files: joiner.onnx (or joiner.int8.onnx); "
                            "or config.json and model.safetensors of an MLX model")


def test_resolve_asr_folder(tmp_path: Path, monkeypatch):
    _touch(tmp_path / "моя-модель", "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
    monkeypatch.chdir(tmp_path)
    c = models.resolve_asr("моя-модель")
    assert c.label == "моя-модель" and c.model is None and c.folder == Path("моя-модель")


def test_resolve_asr_unknown_name():
    with pytest.raises(SystemExit) as e:
        models.resolve_asr("nope")
    assert str(e.value) == ("model not found: nope; available: parakeet-tdt-0.6b-v3, parakeet-tdt-0.6b-v2; "
                            "or a path to a model folder")


def test_resolve_asr_names():
    v2 = models.resolve_asr("parakeet-tdt-0.6b-v2")
    assert v2.label == "parakeet-tdt-0.6b-v2" and v2.folder is None
    assert v2.model.url == ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2")
    default = models.resolve_asr(None)
    assert default.label == "parakeet-tdt-0.6b-v3" and default.model is models.ASR
    assert models.ASR.name == "parakeet-tdt-0.6b-v3-int8"  # cache folder unchanged: no re-download


@pytest.mark.parametrize("spec", ["нет/такой", "нет\\такой", "~/нет-такой-модели-a2t", "./нет", "./file.txt"])
def test_resolve_asr_missing_folder(tmp_path: Path, monkeypatch, spec):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file.txt").write_text("")
    with pytest.raises(SystemExit) as e:
        models.resolve_asr(spec)
    assert str(e.value).startswith("model folder not found: ")


def test_resolve_asr_empty_is_unknown(tmp_path: Path, monkeypatch):
    _touch(tmp_path, "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
    monkeypatch.chdir(tmp_path)  # "" must not become "." even when cwd is a valid model folder
    with pytest.raises(SystemExit) as e:
        models.resolve_asr("")
    assert str(e.value).startswith("model not found: ; available: ")


def test_resolve_asr_root_label(monkeypatch):
    monkeypatch.setattr(models, "asr_files", lambda folder: None)
    root = Path(Path.cwd().anchor)
    assert models.resolve_asr(str(root)).label == str(root)


@pytest.fixture
def gpu(monkeypatch):
    from audio2text import asr_mlx
    def set_(ok: bool, ram: int = 32 << 30):
        monkeypatch.setattr(asr_mlx, "available", lambda: ok)
        monkeypatch.setattr(models, "_ram", lambda: ram)
    return set_


def test_resolve_asr_gpu(gpu):
    gpu(True)
    for device in ("auto", "gpu"):
        c = models.resolve_asr("parakeet-tdt-0.6b-v2", device)
        assert c.mlx == "mlx-community/parakeet-tdt-0.6b-v2" and c.label == "parakeet-tdt-0.6b-v2, GPU"
        assert c.strict == (device == "gpu")
        cpu = models.cpu_choice(c)
        assert cpu.label == "parakeet-tdt-0.6b-v2" and cpu.mlx is None and cpu.model is models.ASR_V2
    assert models.resolve_asr(None, "cpu").mlx is None


def test_resolve_asr_auto_without_gpu_is_cpu(gpu):
    gpu(False)
    c = models.resolve_asr(None, "auto")
    assert c.mlx is None and c.model is models.ASR and c.label == "parakeet-tdt-0.6b-v3"


def test_resolve_asr_gpu_unavailable(gpu):
    gpu(False)
    with pytest.raises(SystemExit) as e:
        models.resolve_asr(None, "gpu")
    assert str(e.value) == "--device gpu needs a Mac with Apple Silicon and the parakeet-mlx package"


def test_resolve_asr_folder_runs_on_cpu(tmp_path: Path, gpu):
    gpu(True)
    d = _touch(tmp_path / "m", "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
    assert models.resolve_asr(str(d), "auto").mlx is None
    with pytest.raises(SystemExit) as e:
        models.resolve_asr(str(d), "gpu")
    assert str(e.value) == ("--device gpu works only with the built-in models or an MLX model folder; "
                            "an ONNX model folder runs on cpu")


ONNX = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")


def test_resolve_asr_mlx_folder_gpu_only(tmp_path: Path, gpu):
    """Folder with only an MLX model: GPU in auto too (even with little RAM), never falls back to cpu."""
    d = _touch(tmp_path / "ft", *models.MLX_FILES)
    gpu(True, ram=8 << 30)
    for device in ("auto", "gpu"):
        c = models.resolve_asr(str(d), device)
        assert c.mlx == d and c.folder is None and c.model is None and c.strict
        assert c.label == "ft" + models.GPU_SUFFIX
    with pytest.raises(SystemExit) as e:
        models.resolve_asr(str(d), "cpu")
    assert str(e.value) == f"model folder {d} holds an MLX model: it runs only on gpu, not with --device cpu"
    gpu(False)
    with pytest.raises(SystemExit) as e:
        models.resolve_asr(str(d), "auto")
    assert str(e.value) == (f"model folder {d} holds an MLX model: it needs a Mac with Apple Silicon "
                            "and the parakeet-mlx package")


def test_resolve_asr_mlx_subfolder(tmp_path: Path, gpu):
    """Layout <model>/mlx: found from the model folder; label is the model name, also when mlx/ is given."""
    m = _touch(tmp_path / "ft" / "mlx", *models.MLX_FILES)
    gpu(True)
    for spec in (tmp_path / "ft", m):
        c = models.resolve_asr(str(spec), "auto")
        assert c.mlx == m and c.label == "ft" + models.GPU_SUFFIX


def test_resolve_asr_folder_onnx_and_mlx(tmp_path: Path, gpu):
    """ONNX + mlx/: cpu runs ONNX; GPU runs MLX, auto may fall back to the folder's ONNX model."""
    d = _touch(tmp_path / "ft", *ONNX)
    m = _touch(d / "mlx", *models.MLX_FILES)
    gpu(True)
    c = models.resolve_asr(str(d), "cpu")
    assert c.folder == d and c.mlx is None and c.label == "ft"
    c = models.resolve_asr(str(d), "auto")
    assert c.mlx == m and c.folder == d and not c.strict
    cpu = models.cpu_choice(c)
    assert cpu.folder == d and cpu.mlx is None and cpu.label == "ft"
    assert models.resolve_asr(str(d), "gpu").strict
    gpu(True, ram=8 << 30)
    assert models.resolve_asr(str(d), "auto").mlx is None


def test_resolve_asr_auto_small_ram_is_cpu(gpu):
    gpu(True, ram=8 << 30)
    assert models.resolve_asr(None, "auto").mlx is None
    assert models.resolve_asr(None, "gpu").mlx == "mlx-community/parakeet-tdt-0.6b-v3"  # explicit: allowed


def test_mlx_revisions_pinned():
    assert set(models.MLX_REVISIONS) == set(models.MLX_REPOS.values())
    assert all(len(sha) == 40 for sha in models.MLX_REVISIONS.values())


def test_mlx_ensure(monkeypatch, tmp_path):
    """Cache first (offline, pinned revision, silent); only a cache miss downloads, after one log line."""
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError
    from audio2text import asr_mlx
    monkeypatch.setenv("AUDIO2TEXT_CACHE", str(tmp_path))
    repo = models.MLX_REPOS[models.ASR_DEFAULT]
    cached, calls, logs = set(), [], []

    def download(r, f, revision=None, cache_dir=None, local_files_only=False):
        calls.append((f, revision, local_files_only))
        if local_files_only and f not in cached:
            raise LocalEntryNotFoundError("miss")
        cached.add(f)
        return str(tmp_path / "snap" / f)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(asr_mlx.NotCached):
        asr_mlx.ensure(repo, log=None)
    assert asr_mlx.ensure(repo, log=logs.append) == tmp_path / "snap"
    assert logs == [f"downloading models: {repo} (GPU), one time only"]
    assert all(rev == models.MLX_REVISIONS[repo] for _, rev, _ in calls)
    calls.clear()
    assert asr_mlx.ensure(repo, log=None) == tmp_path / "snap"
    assert all(offline for *_, offline in calls)
