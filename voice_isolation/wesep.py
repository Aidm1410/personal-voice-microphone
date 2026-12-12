import logging
import time
from collections import deque
from functools import cache

import numpy as np
from scipy import fft
from scipy.special import softmax

from .dsp import RATE, dbfs, rms

ENCODER_ID = "wesep-2024-voxceleb1-ecapa"
FFT_SIZE = 512
SHIFT = 128
VERIFICATION_SAMPLES = int(RATE * 0.65)
DIRECT_CONTEXT_SAMPLES = int(RATE * 1.3)
MIN_VERIFICATION_SAMPLES = int(RATE * 0.20)
ACTIVITY_FRAME = RATE // 100
SHORT_SOUND_FRAMES = 22
SHORT_SOUND_PAUSE = 3
SHORT_SOUND_LOOKAHEAD = (SHORT_SOUND_FRAMES + SHORT_SOUND_PAUSE) * ACTIVITY_FRAME
LOG = logging.getLogger(__name__)


@cache
def fbank_parameters():
    window = np.hanning(400).astype(np.float32) ** 0.85
    freq = np.arange(FFT_SIZE // 2 + 1) * (RATE / FFT_SIZE)
    mel = 1127 * np.log1p(freq / 700)
    edges = np.linspace(1127 * np.log1p(20 / 700), mel[-1], 82)
    down = (edges[2:, None] - mel) / (edges[2:] - edges[1:-1])[:, None]
    up = (mel - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    return window, np.maximum(0, np.minimum(up, down)).astype(np.float32)


def fbank(waveform):
    frames = np.lib.stride_tricks.sliding_window_view(waveform, 400)[::160].copy()
    frames -= frames.mean(1, keepdims=True)
    frames -= 0.97 * np.concatenate((frames[:, :1], frames[:, :-1]), axis=1)
    window, filters = fbank_parameters()
    spectrum = fft.rfft(frames * window, n=FFT_SIZE, axis=1)
    power = spectrum.real ** 2 + spectrum.imag ** 2
    features = np.log(np.maximum(power @ filters.T, np.finfo(np.float32).eps))
    return (features - features.mean(0))[None]


def isolated_short_sound(history, raw, future):
    span = SHORT_SOUND_LOOKAHEAD
    if len(history) < SHORT_SOUND_PAUSE * ACTIVITY_FRAME:
        return False
    audio = np.concatenate((history[-span:], raw, future))
    frames = audio[:len(audio) // ACTIVITY_FRAME * ACTIVITY_FRAME].reshape(-1, ACTIVITY_FRAME)
    power = np.mean(frames ** 2, axis=1)
    active = np.flatnonzero(power > max(1e-6, 0.015 * np.max(power)))
    if not len(active):
        return False
    first, last = active[[0, -1]]
    onset = min(len(history), span)
    return (
        first >= SHORT_SOUND_PAUSE and last < len(frames) - SHORT_SOUND_PAUSE
        and last - first < SHORT_SOUND_FRAMES
        and first * ACTIVITY_FRAME < onset + len(raw)
        and (last + 1) * ACTIVITY_FRAME > onset
    )


class WeSepSeparator:
    def __init__(self, config, vectors, folder, runtimes=None):
        from .models import VAD, model_file, periodic_hann, session, unit, validate_vectors

        self.config = config
        self.isolate_background = config.noise_suppression and config.noise_mode == "voice"
        vectors = validate_vectors(vectors, "wesep")
        self.vectors = np.stack([unit(vector) for vector in vectors])
        self.embedding = np.mean(vectors, axis=0, keepdims=True)
        if runtimes is None:
            self.encoder = session(model_file(folder, "wesep-speaker.onnx"), min(2, config.threads))
            self.vad_runtime = session(model_file(folder, "vad.onnx"))
            self.segmentation = session(model_file(folder, "segmentation.onnx"))
        else:
            self.encoder, self.vad_runtime, self.segmentation, self.network, self.provider = runtimes
        self.segmentation_input = self.segmentation.get_inputs()[0].name
        metadata = self.segmentation.get_modelmeta().custom_metadata_map
        self.frame_center = int(metadata["receptive_field_size"]) // 2
        self.frame_step = int(metadata["receptive_field_shift"])
        self.threshold = float(np.clip(
            0.19 + 0.40 * config.threshold / 100 + 0.20 * (50 - config.sensitivity) / 100, 0.14, 0.77
        ))
        self.window = periodic_hann(FFT_SIZE)
        self.window_power = self.window ** 2
        self.hop, self.context, self.lookahead = {
            "Экономичный": (3840, 1280, 1024), "Игровой": (1920, 1280, 640),
            "Максимальное качество": (3200, 3840, 1280),
        }.get(config.preset, (2560, 2048, 1024))
        self.decision_lookahead = self.lookahead if config.echo or config.suppression == 100 else SHORT_SOUND_LOOKAHEAD
        self.overlap = 160
        self.delay = self.decision_lookahead + self.hop
        self.budget_ms = {"Экономичный": 220, "Игровой": 140, "Максимальное качество": 240}.get(config.preset, 155)
        self._new_vad = VAD
        self._unit = unit
        self.fade = (0.5 - 0.5 * np.cos(np.arange(self.overlap) * np.pi / self.overlap)).astype(np.float32)
        if runtimes is None:
            self.load_network(folder)
        self.reset()

    @property
    def runtimes(self):
        return self.encoder, self.vad_runtime, self.segmentation, self.network, self.provider

    def load_network(self, folder):
        from .models import model_file, session

        config = self.config
        fp32 = model_file(folder, "wesep-separator.onnx")
        quantized = model_file(folder, "wesep-quant.onnx")
        cpu = quantized if quantized.is_file() else fp32
        self.network = session(fp32 if config.compute == "GPU" else cpu, config.threads, config.compute == "GPU")
        self.provider = "DirectML" if config.compute == "GPU" else "CPU INT8" if cpu == quantized else "CPU FP32"
        if config.compute == "Авто":
            import onnxruntime as ort

            if "DmlExecutionProvider" in ort.get_available_providers():
                work = np.zeros(self.hop + self.context + self.lookahead, np.float32)
                self.separate(work)
                tick = time.perf_counter()
                self.separate(work)
                cpu_time = time.perf_counter() - tick
                backup = self.network
                try:
                    self.network = session(fp32, config.threads, gpu=True)
                    self.separate(work)
                    tick = time.perf_counter()
                    self.separate(work)
                    if time.perf_counter() - tick < cpu_time * 0.85:
                        self.provider = "DirectML"
                    else:
                        self.network = backup
                except Exception as exc:
                    LOG.info("DirectML недоступен для WeSep, используется CPU: %s", exc)
                    self.network = backup

    def reset(self):
        self.head = np.zeros(self.context, np.float32)
        self.prev = np.zeros(self.overlap, np.float32)
        self.verification = np.empty(0, np.float32)
        self.residual_verification = np.empty(0, np.float32)
        self.pending = np.empty(0, np.float32)
        self.extracted = deque()
        self.output = np.zeros(self.delay, np.float32)
        self.direct_output = np.zeros(self.delay, dtype=bool)
        self.direct = None
        self.input_history = np.empty(0, np.float32)
        self.solo = False
        self.residual_vad = self._new_vad(self.vad_runtime)
        self.input_vad = self._new_vad(self.vad_runtime)
        self.previous_gain = 0.0
        self.match = 0.0
        self.other = 0.0

    def separate(self, audio):
        padded = np.pad(audio, (FFT_SIZE // 2, FFT_SIZE // 2), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::SHIFT]
        spectrum = fft.rfft(frames * self.window, axis=1)
        features = np.stack((spectrum.real.T, spectrum.imag.T), axis=0)[None]
        output = self.network.run(None, {"spectrum": features, "embedding": self.embedding})[0][0]
        if not np.all(np.isfinite(output)):
            raise RuntimeError("WeSep вернул некорректный сигнал")
        cleaned = (output[0] + 1j * output[1]).T
        frames = fft.irfft(cleaned, n=FFT_SIZE, axis=1) * self.window
        samples = np.zeros(len(padded), np.float32)
        weight = np.zeros_like(samples)
        for i, data in enumerate(frames):
            start = i * SHIFT
            samples[start:start + FFT_SIZE] += data
            weight[start:start + FFT_SIZE] += self.window_power
        return (samples / np.maximum(weight, 1e-6))[FFT_SIZE // 2:FFT_SIZE // 2 + len(audio)]

    def process(self, block):
        self.pending = np.concatenate((self.pending, block))
        window = self.hop + self.lookahead
        # Separation needs less lookahead than the decision about passing the original voice.
        start = len(self.extracted) * self.hop
        while len(self.pending) >= start + window:
            audio = np.concatenate((self.head, self.pending[start:start + window]))
            self.head[:] = audio[self.hop:self.hop + self.context]
            if dbfs(audio) > -65:
                separated = self.separate(audio)
                extracted = separated[self.context:self.context + self.hop + self.overlap].copy()
            else:
                extracted = np.zeros(self.hop + self.overlap, np.float32)
            self.extracted.append(extracted)
            start += self.hop
        while len(self.pending) >= self.delay:
            raw = self.pending[:self.hop]
            self.pending = self.pending[self.hop:]
            extracted = self.extracted.popleft()
            clean = extracted[:self.hop]
            clean[:self.overlap] = self.prev * (1 - self.fade) + clean[:self.overlap] * self.fade
            self.prev[:] = extracted[self.hop:]
            self.verify(clean, raw)
            direct = not self.config.echo and self.confirm_direct(raw, self.pending[:self.decision_lookahead])
            self.output = np.concatenate((self.output, clean))
            self.direct_output = np.concatenate((self.direct_output, np.full(len(clean), direct, dtype=bool)))
        output = self.output[:len(block)]
        self.output = self.output[len(block):]
        self.direct = self.direct_output[:len(block)]
        self.direct_output = self.direct_output[len(block):]
        return output, self.match, self.other

    def confirm_direct(self, raw, future):
        short = (not self.isolate_background and len(future) > self.lookahead
                 and isolated_short_sound(self.input_history, raw, future))
        history = np.concatenate((self.input_history, raw))
        audio = np.concatenate((history, future))[-DIRECT_CONTEXT_SAMPLES:]
        self.input_history = history[-DIRECT_CONTEXT_SAMPLES:]
        onset = len(audio) - len(raw) - len(future)
        continuing = self.solo
        self.solo = False
        logits = self.segmentation.run(None, {self.segmentation_input: audio[None, None]})[0][0]
        probabilities = softmax(logits, axis=-1)
        centers = self.frame_center + np.arange(len(probabilities)) * self.frame_step
        current = probabilities[centers >= onset - self.frame_step]
        previous_activity = self.input_vad.probability
        activity = max(self.input_vad.push(raw), default=0.0)
        overlap = current[:, 4:].sum(axis=1)
        if short:
            return not np.any(overlap >= 0.28)
        confident_speech = np.count_nonzero(
            np.maximum(current[:, 1:4].max(axis=1), overlap) >= 0.82
        ) >= 2
        if max(previous_activity, activity) < 0.10 and not confident_speech and max(
            self.input_vad.push(future, preview=True), default=0.0
        ) < 0.10:
            return not self.isolate_background

        if np.any(overlap >= 0.28):
            return False
        tracks = (probabilities[:, 1:4] >= 0.55).sum(axis=0)
        if np.count_nonzero(tracks >= 3) != 1:
            return False
        identity = self.speaker_similarity(audio[-VERIFICATION_SAMPLES:])
        # A separator can leave the owner's voice in its residual, especially at speech onset.
        threshold = 0.10 + 0.58 * self.threshold
        if continuing and self.other < 0.35:
            threshold -= 0.03
        if 0.16 <= identity < threshold and len(audio) > VERIFICATION_SAMPLES:
            identity = max(identity, self.speaker_similarity(audio))
        self.solo = identity >= max(0.24, threshold)
        if self.solo:
            self.match = max(self.match, float(np.clip(identity / self.threshold, 0, 1)) ** 4)
        return self.solo

    def verify(self, clean, raw):
        self.verification = np.concatenate((self.verification, clean))[-VERIFICATION_SAMPLES:]
        cosine = self.speaker_similarity(self.verification) if dbfs(clean) > -72 else 0.0
        config = self.config
        threshold = self.threshold
        self.match = float(np.clip(cosine / threshold, 0, 1)) ** 4
        floor = 1 - config.suppression / 100
        if self.isolate_background:
            floor = min(floor, 0.008)
        gain = floor + (1 - floor) * self.match
        if cosine >= threshold * 0.6 and gain < self.previous_gain:
            gain += (self.previous_gain - gain) * np.exp(-1000 * self.hop / RATE / config.hold_ms)
        envelope = np.full(len(clean), gain, np.float32)
        envelope[:self.overlap] = self.previous_gain * (1 - self.fade) + gain * self.fade
        self.previous_gain = gain
        self.estimate_other(raw, clean, threshold)
        clean *= envelope

    def speaker_similarity(self, samples):
        level = rms(samples)
        if len(samples) < MIN_VERIFICATION_SAMPLES or level < 0.0002:
            return 0.0
        # Gain normalization keeps quiet speech above the mel feature floor.
        features = fbank(samples * (0.03 / level))
        vector = self.encoder.run(None, {"features": features})[0].reshape(-1)
        matches = self.vectors @ self._unit(vector)
        return float(np.mean(np.sort(matches)[-min(len(matches), 2):]))

    def estimate_other(self, raw, clean, threshold):
        # The separator can change gain. Cancel the aligned target before applying output attenuation.
        scale = np.dot(raw, clean) / max(float(np.dot(clean, clean)), 1e-10)
        residual = raw - clean * (scale * self.match)
        self.residual_verification = np.concatenate((self.residual_verification, residual))[-VERIFICATION_SAMPLES:]
        self.residual_vad.push(residual)
        activity = self.residual_vad.probability
        self.other = 0.0
        if len(self.residual_verification) >= MIN_VERIFICATION_SAMPLES and activity >= 0.35 and dbfs(residual) > -58:
            identity = self.speaker_similarity(self.residual_verification)
            same_speaker = float(np.clip(identity / threshold, 0, 1)) ** 2
            self.other = activity * (1 - same_speaker)
