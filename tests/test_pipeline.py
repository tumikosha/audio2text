from types import SimpleNamespace

import numpy as np

from audio2text import asr, asr_mlx, diarize, media, models, pipeline, vad
from audio2text.media import SR


def test_head_cut_last_wide_gap_in_window():
    chunks = [[0.0, 20.0], [20.5, 40.0], [42.0, 55.0], [57.0, 61.0], [65.0, 90.0]]
    assert pipeline.head_cut(chunks) == 56.0  # gap 40-42 too early to win, 61-65 mid 63 > 60, 20-20.5 too narrow


def test_head_cut_none():
    assert pipeline.head_cut([[0.0, 30.0], [30.3, 60.0], [60.2, 90.0]]) is None


def _fake(monkeypatch, dur, chunks, vad_s=0.0):
    """Fake clock: VAD over the whole file takes vad_s, ASR runs at 1 s per 1 s of audio."""
    calls = []
    logs = []
    clock = [0.0]
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def vad_chunks(audio, vad_dir, **k):
        clock[0] += vad_s
        return chunks
    monkeypatch.setattr(media, "load_audio", lambda p: np.zeros(int(dur * SR), np.float32))
    monkeypatch.setattr(models, "ensure", lambda m, cache=None, log=print: m.name)
    monkeypatch.setattr(asr, "load_recognizer", lambda d, n: "rec")
    monkeypatch.setattr(diarize, "load_extractor", lambda d, n: "ext")
    monkeypatch.setattr(vad, "vad_chunks", vad_chunks)

    def transcribe(rec, audio, vad_dir, max_len=30.0, chunks=None, bar=None):
        a, b = (chunks[0][0], chunks[-1][1]) if chunks else (0.0, len(audio) / SR)
        clock[0] += b - a
        calls.append((a, b) if chunks else round(b, 2))
        return [{"s": a, "e": b, "text": "a."}]

    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(diarize, "diarize",
                        lambda ext, audio, segs: ([{**s, "speaker": "SPEAKER_00"} for s in segs], {"SPEAKER_00": {}}))
    return calls, logs


def test_transcribe_file_split_no_double_work(monkeypatch, tmp_path):
    calls, logs = _fake(monkeypatch, 300.0, [[0.0, 50.0], [52.0, 300.0]])
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert calls == [(0.0, 50.0), (52.0, 300.0)]  # chunks from the one VAD pass, no second VAD, no shift
    assert [(s["s"], s["e"]) for s in doc["segments"]] == [(0.0, 50.0), (52.0, 300.0)]
    assert doc["transcript"] == "локально, parakeet-tdt-0.6b-v3" and doc["audio_s"] == 300.0
    assert any(m.startswith("duration 0:05:00, estimate ~") and m.endswith(" min") for m in logs)


def test_transcribe_file_no_gap_measures_then_full(monkeypatch, tmp_path):
    calls, logs = _fake(monkeypatch, 300.0, [[0.0, 300.0]])
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert calls == [60.0, (0.0, 300.0)]
    assert [(s["s"], s["e"]) for s in doc["segments"]] == [(0.0, 300.0)]


def test_transcribe_file_short_once(monkeypatch, tmp_path):
    calls, logs = _fake(monkeypatch, 45.0, [])
    pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert calls == [45.0]
    assert "duration 0:00:45" in logs


def test_estimate_does_not_scale_full_file_vad(monkeypatch, tmp_path):
    """Head 51 s of ASR (cut at 51) takes 50 s -> 300 s of audio ~ 294 s; full-file VAD 60 s is added once, not x6."""
    calls, logs = _fake(monkeypatch, 300.0, [[0.0, 50.0], [52.0, 300.0]], vad_s=60.0)
    pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert "duration 0:05:00, estimate ~6 min" in logs  # (50 / 51 * 300 + 60) / 60 = 5.9; scaled VAD would be ~11


def test_transcribe_file_user_folder(monkeypatch, tmp_path):
    calls, logs = _fake(monkeypatch, 45.0, [])
    asked = []
    monkeypatch.setattr(models, "ensure_all", lambda ms, log=print: asked.extend(m.name for m in ms) or
                        [m.name for m in ms])
    dirs = []
    monkeypatch.setattr(asr, "load_recognizer", lambda d, n: dirs.append(d) or "rec")
    folder = tmp_path / "my-model"
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append,
                                   model=models.AsrChoice("my-model", folder=folder))
    assert asked == ["silero-vad", "nemo-titanet-small"] and dirs == [folder]
    assert doc["transcript"] == "локально, my-model"


def test_transcribe_file_gpu(monkeypatch, tmp_path):
    """GPU: the ONNX ASR model is not downloaded; the MLX model folder from asr_mlx.ensure is loaded."""
    calls, logs = _fake(monkeypatch, 45.0, [])
    asked = []
    monkeypatch.setattr(models, "ensure_all", lambda ms, log=print: asked.extend(m.name for m in ms) or
                        [m.name for m in ms])
    monkeypatch.setattr(asr, "load_recognizer", lambda d, n: (_ for _ in ()).throw(AssertionError("cpu loaded")))
    monkeypatch.setattr(asr_mlx, "ensure", lambda repo, log=print: tmp_path / repo)
    loaded = []
    monkeypatch.setattr(asr_mlx, "load_recognizer", lambda d: loaded.append(d) or "rec")
    model = models.AsrChoice("m, GPU", model=models.ASR, mlx="org/m")
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append, model=model)
    assert asked == ["silero-vad", "nemo-titanet-small"] and loaded == [tmp_path / "org/m"]
    assert doc["transcript"] == "локально, m, GPU"


def _gpu_breaks(monkeypatch, tmp_path, error):
    calls, logs = _fake(monkeypatch, 45.0, [])
    asked = []
    monkeypatch.setattr(models, "ensure_all", lambda ms, log=print: asked.extend(m.name for m in ms) or
                        [m.name for m in ms])
    monkeypatch.setattr(asr_mlx, "ensure", lambda repo, log=print: (_ for _ in ()).throw(error))
    return asked, logs


def test_transcribe_file_gpu_auto_falls_back_to_cpu(monkeypatch, tmp_path):
    """auto: no network for the GPU model -> one log line, the cpu model, as before the GPU path existed."""
    asked, logs = _gpu_breaks(monkeypatch, tmp_path, SystemExit("cannot download model: org/m: offline"))
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append,
                                   model=models.AsrChoice("m" + models.GPU_SUFFIX, model=models.ASR, mlx="org/m"))
    assert "GPU recognition unavailable (cannot download model: org/m: offline), using cpu" in logs
    assert asked == [models.ASR.name, "silero-vad", "nemo-titanet-small"]
    assert doc["transcript"] == "локально, m"


def test_transcribe_file_gpu_strict_fails(monkeypatch, tmp_path):
    asked, logs = _gpu_breaks(monkeypatch, tmp_path, RuntimeError("metal"))
    model = models.AsrChoice("m" + models.GPU_SUFFIX, model=models.ASR, mlx="org/m", strict=True)
    try:
        pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append, model=model)
    except SystemExit as e:
        assert str(e) == "GPU recognition failed: RuntimeError: metal"
    else:
        raise AssertionError("must fail")
    assert asked == []


def test_transcribe_file_gpu_auto_load_error_falls_back(monkeypatch, tmp_path):
    """auto: model is cached but MLX/Metal fails to load (or warm up) -> cpu."""
    calls, logs = _fake(monkeypatch, 45.0, [])
    monkeypatch.setattr(models, "ensure_all", lambda ms, log=print: [m.name for m in ms])
    monkeypatch.setattr(asr_mlx, "ensure", lambda repo, log=print: tmp_path)
    monkeypatch.setattr(asr_mlx, "load_recognizer", lambda d: (_ for _ in ()).throw(RuntimeError("metal")))
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append,
                                   model=models.AsrChoice("m" + models.GPU_SUFFIX, model=models.ASR, mlx="org/m"))
    assert "GPU recognition unavailable (RuntimeError: metal), using cpu" in logs
    assert doc["transcript"] == "локально, m"
