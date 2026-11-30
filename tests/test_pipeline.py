from types import SimpleNamespace

import numpy as np

from audio2text import asr, asr_mlx, diarize, media, models, pipeline, vad
from audio2text.media import SR


def test_head_count_by_speech():
    chunks = [[0.0, 20.0], [20.5, 40.0], [42.0, 55.0]]
    assert pipeline.head_count(chunks) == 2           # 20 + 19.5 >= 30 s of speech
    assert pipeline.head_count([[281.0, 283.0], [291.0, 301.0], [302.0, 324.0], [328.0, 336.0]]) == 3  # late start
    assert pipeline.head_count([[0.0, 5.0]]) == 1      # little speech: all of it
    assert pipeline.head_count([]) == 0


def _fake(monkeypatch, dur, chunks, vad_s=0.0, win_s=0.0):
    """Fake clock: VAD over the whole file takes vad_s, ASR runs at 1 s per 1 s of audio, a speaker window win_s."""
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

    def embed(ext, audio, wins, progress=True):
        clock[0] += win_s * len(wins)
    monkeypatch.setattr(diarize, "embed", embed)

    def transcribe(rec, audio, vad_dir, max_len=30.0, chunks=None, bar=None):
        """1 s of clock per 1 s of speech (chunk lengths); one segment per chunk."""
        if chunks is None:
            calls.append(round(len(audio) / SR, 2))
            clock[0] += len(audio) / SR
            return [{"s": 0.0, "e": len(audio) / SR, "text": "a."}]
        calls.append([tuple(c) for c in chunks])
        clock[0] += sum(b - a for a, b in chunks)
        return [{"s": a, "e": b, "text": "a."} for a, b in chunks]

    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(diarize, "diarize",
                        lambda ext, audio, segs: ([{**s, "speaker": "SPEAKER_00"} for s in segs], {"SPEAKER_00": {}}))
    return calls, logs


def test_transcribe_file_split_no_double_work(monkeypatch, tmp_path):
    calls, logs = _fake(monkeypatch, 300.0, [[0.0, 20.0], [20.5, 40.0], [52.0, 300.0]])
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert calls == [[(0.0, 20.0), (20.5, 40.0)], [(52.0, 300.0)]]  # one VAD pass, the head is not decoded again
    assert [(s["s"], s["e"]) for s in doc["segments"]] == [(0.0, 20.0), (20.5, 40.0), (52.0, 300.0)]
    assert doc["transcript"] == "локально, parakeet-tdt-0.6b-v3" and doc["audio_s"] == 300.0


def test_estimate_scales_by_speech_not_file_length(monkeypatch, tmp_path):
    """Speech starts at 281 s (week 3 of a real call): the head is the first 30 s of speech, not the silent minute."""
    chunks = [[281.0, 301.0], [302.0, 324.0]] + [[float(t), t + 20.0] for t in range(330, 5390, 25)]
    calls, logs = _fake(monkeypatch, 5394.0, chunks)
    pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    speech = sum(b - a for a, b in chunks)
    assert f"duration 1:29:54, speech {pipeline._hms(speech)}, estimate ~{pipeline._hms(speech)}" in logs


def test_transcribe_file_short_once(monkeypatch, tmp_path):
    calls, logs = _fake(monkeypatch, 45.0, [])
    pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert calls == [45.0]
    assert "duration 0:00:45" in logs


def test_estimate_does_not_scale_full_file_vad(monkeypatch, tmp_path):
    """Head 39.5 s of speech takes 39.5 s -> 287.5 s of speech; full-file VAD 60 s is added once, not scaled."""
    calls, logs = _fake(monkeypatch, 300.0, [[0.0, 20.0], [20.5, 40.0], [52.0, 300.0]], vad_s=60.0)
    pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    assert "duration 0:05:00, speech 0:04:48, estimate ~0:05:48" in logs  # 287.5 + 60; scaled VAD would be ~8 min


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


def test_transcribe_file_gpu_local_folder(monkeypatch, tmp_path):
    """MLX model folder of the user: loaded as is, nothing downloaded (no asr_mlx.ensure)."""
    calls, logs = _fake(monkeypatch, 45.0, [])
    monkeypatch.setattr(models, "ensure_all", lambda ms, log=print: [m.name for m in ms])
    monkeypatch.setattr(asr_mlx, "ensure", lambda repo, log=print: (_ for _ in ()).throw(AssertionError("ensure")))
    loaded = []
    monkeypatch.setattr(asr_mlx, "load_recognizer", lambda d: loaded.append(d) or "rec")
    model = models.AsrChoice("ft, GPU", mlx=tmp_path / "ft", strict=True)
    doc = pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append, model=model)
    assert loaded == [tmp_path / "ft"] and doc["transcript"] == "локально, ft, GPU"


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


def test_estimate_includes_speakers(monkeypatch, tmp_path):
    """Head 39.5 s of speech: ASR 39.5 s, speakers 0.1 s per window; both lines count speaker time."""
    chunks = [[0.0, 20.0], [20.5, 40.0], [52.0, 300.0]]
    calls, logs = _fake(monkeypatch, 300.0, chunks, win_s=0.1)
    pipeline.transcribe_file(tmp_path / "a.wav", log=logs.append)
    head_wins = len(diarize.windows({0: (0.0, 20.0), 1: (20.5, 40.0)}, 300.0))
    all_wins = len(diarize.windows({i: tuple(c) for i, c in enumerate(chunks)}, 300.0))
    est = (39.5 + 0.1 * head_wins) / 39.5 * 287.5
    assert f"duration 0:05:00, speech 0:04:48, estimate ~{pipeline._hms(est)}" in logs
    line = [x for x in logs if x.startswith("transcribed in")][0]
    assert line.endswith(f"finding speakers, estimate ~{pipeline._hms(0.1 * all_wins)}")
