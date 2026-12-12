import time
from dataclasses import dataclass
from threading import Event

import numpy as np
import psutil
import sounddevice as sd
import soundfile as sf
from scipy import signal

from .audio import adc_clock, corresponding_input, devices, mono, select, stream_options
from .dsp import RATE, VoiceEffect, VoiceOutput, dbfs, resample
from .models import create_noise_suppressor, create_separator


def read_audio(path):
    with sf.SoundFile(path) as file:
        if not file.frames or file.frames / file.samplerate > 180:
            raise ValueError("Выберите аудиофайл длительностью до трёх минут")
        raw = mono(file.read(dtype="float32", always_2d=True))
        return resample(raw, file.samplerate)


@dataclass(slots=True)
class Evaluation:
    original: np.ndarray
    filtered: np.ndarray
    report: dict


def evaluate(settings, vectors, raw, target=None, interference=None, folder=None):
    start = time.perf_counter()
    separator = create_separator(settings, vectors) if folder is None else create_separator(settings, vectors, folder)
    initialization = time.perf_counter() - start
    voice_output = VoiceOutput(RATE, separator.delay)
    effect_output = VoiceEffect(RATE)
    noise = create_noise_suppressor(RATE) if settings.noise_suppression else None
    latency = separator.delay
    if noise:
        latency += noise.delay
    input_gain = 10.0 ** (settings.gain_db / 20)
    size = RATE * settings.block_ms // 1000
    tail = len(raw) % size
    prepared = np.pad(raw, (0, (-tail) % size + size * (1 + latency // size)))
    out = np.empty_like(prepared)
    timing = []
    process = psutil.Process()
    max_rss = process.memory_info().rss
    cpu_start = process.cpu_times()
    start = time.perf_counter()
    for offset in range(0, len(prepared), size):
        tick = time.perf_counter()
        chunk = prepared[offset:offset + size] * input_gain
        block, _, _ = separator.process(np.clip(chunk, -1, 1))
        rendered = voice_output.apply(block, chunk, getattr(separator, "direct", None))
        if noise:
            rendered = noise.push(rendered, isolation=settings.noise_mode == "voice")
        rendered = effect_output.apply(rendered, settings.effect, settings.pitch_shift, settings.effect_strength)
        out[offset:offset + size] = np.clip(rendered * (settings.volume / 100), -1, 1)
        timing.append(time.perf_counter() - tick)
        if offset % (25 * size) == 0:
            max_rss = max(max_rss, process.memory_info().rss)
    elapsed = time.perf_counter() - start
    cpu_end = process.cpu_times()
    filtered = out[latency:latency + len(raw)].copy()
    report = {
        "Провайдер": separator.provider,
        "Вход, dBFS": round(dbfs(raw), 2),
        "Выход, dBFS": round(dbfs(filtered), 2),
        "Открытие модели, с": round(initialization, 3),
        "RTF": round(elapsed / (len(raw) / RATE), 3),
        "p95 вычисления блока, мс": round(np.percentile(timing, 95) * 1000, 3),
        "Алгоритмическая задержка, мс": round((separator.delay + (noise.delay if noise else 0)) * 1000 / RATE + effect_output.delay_ms, 1),
        "Макс. RSS, МБ": round(max_rss / 2 ** 20, 1),
        "CPU, % одного ядра": round(100 * (cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system) / elapsed, 1),
    }
    if target is not None:
        report.update(reference_metrics(raw, filtered, target, interference))
    return Evaluation(raw, filtered, report)


def si_sdr(output, reference):
    reference = reference.astype(np.float64) - np.mean(reference)
    estimate = output.astype(np.float64) - np.mean(output)
    energy = np.dot(reference, reference)
    if energy < 1e-10:
        return None
    projection = np.dot(estimate, reference) / energy * reference
    error = estimate - projection
    return float(10 * np.log10((np.dot(projection, projection) + 1e-12) / (np.dot(error, error) + 1e-12)))


def reference_metrics(raw, filtered, target, interference=None):
    from pystoi import stoi

    if len(target) != len(raw) or (interference is not None and len(interference) != len(raw)):
        raise ValueError("Смесь и эталонные дорожки должны быть выровнены и иметь одинаковую длительность")
    result = {}
    score_in, score_out = si_sdr(raw, target), si_sdr(filtered, target)
    if score_in is not None and dbfs(target) > -65:
        result["SI-SDR вход, дБ"] = round(score_in, 2)
        result["SI-SDR выход, дБ"] = round(score_out, 2)
        result["Улучшение SI-SDR, дБ"] = round(score_out - score_in, 2)
        if len(target) >= RATE:
            result["STOI вход"] = round(float(stoi(target, raw, RATE)), 3)
            result["STOI выход"] = round(float(stoi(target, filtered, RATE)), 3)
    if interference is not None:
        width = RATE // 20
        size = len(raw) // width * width
        def frames(x):
            return np.mean(x[:size].reshape(-1, width) ** 2, axis=1)

        own, other, raw_level, filtered_level = map(frames, (target, interference, raw, filtered))
        absent = (own < 10 ** -5.5) & (other > 10 ** -4.5)
        if np.any(absent):
            suppression = 10 * np.log10((raw_level[absent].mean() + 1e-12) / (filtered_level[absent].mean() + 1e-12))
            leaked = filtered_level[absent] > np.maximum(other[absent] * 0.01, 10 ** -5.5)
            result["Подавление без владельца, дБ"] = round(float(suppression), 2)
            result["Утечки в 50 мс окнах, %"] = round(float(np.mean(leaked)) * 100, 2)
    return result


def cable_delay(settings):
    items, _, _ = devices()
    output = select(items, settings.cable, -1, "outputs", True)
    input_ = corresponding_input(output, items) if output else None
    if not output or not input_:
        raise ValueError("Обе стороны VB-CABLE должны быть включены в Windows")
    rate = settings.sample_rate
    block = rate // 50
    duration = 0.11
    time_axis = np.arange(int(rate * duration)) / rate
    pulse = (0.05 * signal.chirp(time_axis, 670, duration, 3600) * signal.windows.hann(len(time_axis))).astype(np.float32)
    track = np.concatenate((np.zeros(12 * block, np.float32), pulse, np.zeros(30 * block, np.float32)))
    output_offset = 0
    playback_start = None
    captured = []
    completed = Event()

    def render(outdata, frames, timing, status):
        nonlocal output_offset, playback_start
        if playback_start is None:
            playback_start = time.perf_counter() + timing.outputBufferDacTime - timing.currentTime
        outdata.fill(0)
        part = track[output_offset:output_offset + frames]
        outdata[:len(part)] = part[:, None]
        output_offset += frames
        if output_offset >= len(track):
            completed.set()

    def capture(indata, frames, timing, status):
        if not status.input_overflow:
            stamp = adc_clock(time.perf_counter(), timing, frames / rate)
            captured.append((stamp, mono(indata)))

    with sd.InputStream(callback=capture, **stream_options(input_, rate, block, min(2, input_.inputs))):
        with sd.OutputStream(callback=render, **stream_options(output, rate, block, min(2, output.outputs))):
            if not completed.wait(4):
                raise RuntimeError("Виртуальный кабель не передал сигнал вовремя")
    if not captured or playback_start is None:
        raise RuntimeError("На виртуальном микрофоне нет данных")
    recorded = np.concatenate([part for _, part in captured])
    if len(recorded) < len(pulse):
        raise RuntimeError("Получено слишком мало данных от виртуального микрофона")
    correlation = signal.correlate(recorded, pulse, mode="valid", method="fft")
    peak = int(np.argmax(np.abs(correlation)))
    segment = recorded[peak:peak + len(pulse)]
    strength = abs(correlation[peak]) / max(1e-10, np.linalg.norm(segment) * np.linalg.norm(pulse))
    if strength < 0.45 or dbfs(segment) < -62:
        raise RuntimeError("Контрольный сигнал не найден. Проверьте устройство, громкость и маршрутизацию VB-CABLE.")
    for stamp, part in captured:
        if peak < len(part):
            observed = stamp + peak / rate
            break
        peak -= len(part)
    return max(0.0, 1000 * (observed - playback_start - 12 * block / rate))
