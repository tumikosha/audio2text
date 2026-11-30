"""Конвейер для одного файла: аудио -> VAD + распознавание -> говорящие -> doc для markdown."""

from __future__ import annotations

import time
from pathlib import Path

from tqdm import tqdm

from . import asr, asr_mlx, diarize, media, models, vad
from .progress import spinner
from .markdown import _hms

HEAD_S = 60.0  # файл не длиннее этого распознаётся сразу, без оценки времени
HEAD_SPEECH_S = 30.0  # скорость меряется на первых кусках VAD, где речи набралось не меньше этого


def head_count(chunks: list[list[float]]) -> int:
    """Сколько первых кусков VAD взять на замер скорости: пока речи в них меньше HEAD_SPEECH_S. Замер по речи, а не
    по первым секундам файла: в записи, где речь начинается через минуты (заставка, музыка, ожидание), первые
    секунды почти ничего не стоят, и оценка выходила в разы меньше настоящего времени."""
    speech = 0.0
    for k, (a, b) in enumerate(chunks):
        speech += b - a
        if speech >= HEAD_SPEECH_S:
            return k + 1
    return len(chunks)


def _bar(dur: float, done: float = 0.0) -> tqdm:
    """Полоса распознавания в stderr, в секундах аудио; не в терминале (CI, перенаправление) выключена."""
    return tqdm(total=round(dur, 1), initial=round(done, 1), desc="transcribing", disable=None, leave=False,
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n:.0f}/{total:.0f} s [{elapsed}<{remaining}]")


def _gpu_recognizer(model: models.AsrChoice, log):
    """Распознаватель MLX для model.mlx: папка пользователя как есть; репозиторий — из кэша, иначе скачать (строка
    о скачивании — не под спиннером). Не скачался или не загрузился: strict (явный --device gpu или другой модели
    нет) — ошибка; иначе строка в log и None (cpu)."""
    try:
        if isinstance(model.mlx, Path):
            folder = model.mlx
        else:
            try:
                folder = asr_mlx.ensure(model.mlx, log=None)
            except asr_mlx.NotCached:
                folder = asr_mlx.ensure(model.mlx, log=log)
        with spinner("loading models"):
            return asr_mlx.load_recognizer(folder)
    except (SystemExit, Exception) as e:  # SystemExit — ошибка скачивания из asr_mlx.ensure
        reason = e.code if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
        if model.strict:
            raise SystemExit(f"GPU recognition failed: {reason}")
        log(f"GPU recognition unavailable ({reason}), using cpu")
        return None


def transcribe_file(path: Path, log=print, model: models.AsrChoice | None = None) -> dict:
    """Файл -> {"source", "transcript", "audio_s", "speakers", "segments"}. Аудио читается до загрузки моделей:
    не медиафайл падает сразу, без скачивания 0.5 ГБ. model — из models.resolve_asr; None — по умолчанию."""
    model = model or models.resolve_asr(None)
    with spinner("reading audio"):
        audio = media.load_audio(path)
    dur = len(audio) / media.SR
    n = asr.threads()
    rec = _gpu_recognizer(model, log) if model.mlx else None
    if model.mlx and rec is None:
        model = models.cpu_choice(model)
    if model.folder or model.mlx:  # своя папка или GPU: ONNX-модель распознавания не качается
        vad_dir, spk_dir = models.ensure_all([models.VAD, models.SPEAKER], log=log)
        asr_dir = model.folder
    else:
        asr_dir, vad_dir, spk_dir = models.ensure_all([model.model, models.VAD, models.SPEAKER], log=log)
    with spinner("loading models"):
        if rec is None:
            rec = asr.load_recognizer(asr_dir, n)
        extractor = diarize.load_extractor(spk_dir, n)
    t0 = time.monotonic()
    if dur <= HEAD_S:
        log(f"duration {_hms(dur)}")
        with _bar(dur) as bar:
            segs = asr.transcribe(rec, audio, vad_dir, bar=bar)
            bar.update(bar.total - bar.n)  # хвост после последнего куска VAD
    else:
        with spinner("finding speech"):
            chunks = vad.vad_chunks(audio, vad_dir)
        vad_took = time.monotonic() - t0  # VAD всего файла: прибавляется к оценке один раз, не масштабируется
        k = head_count(chunks)
        head_speech = sum(b - a for a, b in chunks[:k])
        t1 = time.monotonic()
        with spinner("estimating time"):
            # куски VAD декодируются независимо: первые k идут в итог, замер не повторяется
            head = asr.transcribe(rec, audio, vad_dir, chunks=chunks[:k])
            took = time.monotonic() - t1
            # говорящие: эмбеддинги окон тех же кусков (доли секунды), скорость — секунды на окно
            head_wins = diarize.speech_windows(head, dur)[1]
            t2 = time.monotonic()
            if head_wins:
                diarize.embed(extractor, audio, head_wins, progress=False)
            spk_rate = (time.monotonic() - t2) / len(head_wins) if head_wins else None
        spk_head = spk_rate * len(head_wins) if spk_rate else 0.0
        speech = sum(b - a for a, b in chunks)
        est = vad_took + ((took + spk_head) / head_speech * speech if head_speech else 0.0)
        log(f"duration {_hms(dur)}, speech {_hms(speech)}, estimate ~{_hms(est)}")
        with _bar(dur, chunks[k - 1][1] if k else 0.0) as bar:  # полоса после строки оценки: вывод не перемешивается
            segs = head + asr.transcribe(rec, audio, vad_dir, chunks=chunks[k:], bar=bar)
            bar.update(bar.total - bar.n)  # хвост после последнего куска VAD
    eta = ""
    if dur > HEAD_S and spk_rate:
        eta = f", estimate ~{_hms(spk_rate * len(diarize.speech_windows(segs, dur)[1]))}"
    log(f"transcribed in {_hms(time.monotonic() - t0)}, finding speakers{eta}")
    segs, speakers = diarize.diarize(extractor, audio, segs)
    log(f"done in {_hms(time.monotonic() - t0)}")
    return {"source": str(path), "transcript": f"локально, {model.label}", "audio_s": round(dur, 1), "speakers": speakers,
            "segments": segs}
