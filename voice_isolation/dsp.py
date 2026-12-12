from functools import cache
from math import gcd

import numpy as np
from scipy import fft, signal
from scipy.ndimage import uniform_filter1d

from .settings import VOICE_STYLES

RATE = 16000
HOP = 160
VOICE_TONE_TAPS = 129


@cache
def voice_tone(rate, effect):
    style = VOICE_STYLES[effect]
    nyquist = rate / 2
    ratio = 2 ** (style.semitones / 12)
    cutoff = 0.92 * nyquist / max(1.0, ratio)
    frequencies = [0, 210, 480, 900, 1800, 3000, cutoff * 0.90, cutoff, nyquist]
    gains = [0, style.bass, style.body, style.body, style.presence, style.presence, 1.0, 0.0, 0.0]
    return signal.firwin2(VOICE_TONE_TAPS, frequencies, gains, fs=rate).astype(np.float32)


@cache
def radio_band(rate):
    return signal.firwin(129, [550, 2900], pass_zero=False, fs=rate).astype(np.float32)


def rms(samples):
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


def dbfs(samples):
    return 20 * np.log10(max(rms(samples), 1e-6))


def resample(samples, source_rate, destination_rate=RATE):
    if source_rate == destination_rate:
        return np.asarray(samples, dtype=np.float32)
    ratio = gcd(source_rate, destination_rate)
    return signal.resample_poly(samples, destination_rate // ratio, source_rate // ratio).astype(np.float32)


class StreamResampler:
    def __init__(self, source_rate, destination_rate):
        divisor = gcd(source_rate, destination_rate)
        self.up = destination_rate // divisor
        self.down = source_rate // divisor
        width = max(self.up, self.down)
        half = 8 * width
        self.delay = half / (source_rate * self.up) if width > 1 else 0.0
        self.kernel = signal.firwin(2 * half + 1, 0.94 / width).astype(np.float32) * self.up
        self.history = np.zeros((half * 2 + self.up - 1) // self.up + self.down, np.float32)
        self.history = self.history[: len(self.history) // self.down * self.down].copy()
        self.phase = 0

    def push(self, x):
        if self.up == self.down:
            return x
        source = np.concatenate((self.history, x))
        if self.phase:
            source = np.pad(source, (self.phase, 0))
        first = (len(source) - len(x)) * self.up
        last = first + len(x) * self.up
        result = signal.upfirdn(self.kernel, source, up=self.up, down=self.down)
        self.history[:] = np.concatenate((self.history, x))[-len(self.history):]
        self.phase = (self.phase + len(x)) % self.down
        return result[(first + self.down - 1) // self.down:(last + self.down - 1) // self.down]


class NoiseSuppressor:
    """Reduce background noise while protecting short voiced sounds."""

    def __init__(self, rate, vad=None):
        self.delay = self.hop = rate // 100
        self.window = np.sin(np.pi * np.arange(2 * self.hop) / (2 * self.hop)).astype(np.float32)
        self.head = np.zeros(self.hop, np.float32)
        self.tail = np.zeros(self.hop, np.float32)
        self.noise = None
        self.vad = vad
        if vad is not None:
            self.speech_input = StreamResampler(rate, RATE)
            self.speech_history = np.zeros(HOP, np.float32)
            self.lookahead = SampleDelay(6 * self.hop, np.float32)
            self.delay += 6 * self.hop
            self.speech_hold = 0
            self.voiced_hold = 0
            self.gate = 0.28
            self.transients = (0.0, 0.0, 0.0)
            self.attack = np.exp(-np.arange(1, self.hop + 1) / (0.008 * rate)).astype(np.float32)
            self.release = np.exp(-np.arange(1, self.hop + 1) / (0.025 * rate)).astype(np.float32)

    def push(self, samples, *, isolation=False):
        output = np.empty_like(samples)
        for dry, wet in zip(samples.reshape(-1, self.hop), output.reshape(-1, self.hop)):
            frame = np.concatenate((self.head, dry))
            self.head[:] = dry
            speech_protected = False
            if self.vad is not None:
                speech_chunk = self.speech_input.push(dry)
                self.vad.push(speech_chunk)
                speech_frame = np.concatenate((self.speech_history, speech_chunk))
                self.speech_history[:] = speech_chunk
                speech = self.vad.probability >= (0.15 if isolation else 0.22)
                self.speech_hold = (24 if isolation else 18) if speech else max(0, self.speech_hold - 1)
                voiced = not self.speech_hold and self.is_short_voice(speech_frame)
                self.voiced_hold = 13 if voiced else max(0, self.voiced_hold - 1)
                speech_protected = bool(self.speech_hold or self.voiced_hold)
            spectrum = fft.rfft(frame * self.window)
            power = np.abs(spectrum) ** 2
            background = np.minimum(power, 2 * uniform_filter1d(power, size=9))
            if self.noise is None:
                self.noise = np.maximum(0.35 * background, 1e-9)
            subtraction, floor, rising = 1.8, 0.25, 0.025
            if isolation and self.vad is not None:
                # Keep the noise estimate from absorbing quiet speech and its trailing consonants.
                if speech_protected:
                    subtraction, floor, rising = 1.2, 0.45, 0.006
                else:
                    subtraction, floor, rising = 2.4, 0.25, 0.05
            adaptation = np.where(background < self.noise, 0.06, rising)
            self.noise += adaptation * (np.minimum(background, 3 * self.noise) - self.noise)
            gain = np.clip(1 - subtraction * self.noise / np.maximum(power, 1e-9), floor, 1.0)
            rendered = fft.irfft(spectrum * gain, n=len(frame)) * self.window
            wet[:] = self.tail + rendered[:self.hop]
            self.tail[:] = rendered[self.hop:]
            if self.vad is not None:
                # The overlap-add output is one hop behind the current input.
                roughness = rms(np.diff(frame[self.hop - 1:]))
                earlier, previous, crest = self.transients
                if crest > 4 and previous > max(0.004, 3 * earlier, 3 * roughness):
                    wet *= 0.45 if isolation and not speech_protected else 0.6
                self.transients = (previous, roughness, float(np.max(np.abs(dry))) / max(1e-6, rms(dry)))
                quiet, brief = (0.16, 0.96) if isolation else (0.28, 0.85)
                target = 1.0 if self.speech_hold else brief if self.voiced_hold else quiet
                curve = self.attack if target > self.gate else self.release
                envelope = target + (self.gate - target) * curve
                wet[:] = self.lookahead.push(wet) * envelope
                self.gate = float(envelope[-1])
        return output

    @staticmethod
    def is_short_voice(frame):
        # A brief vowel can be periodic before the VAD has seen a full speech frame.
        if rms(frame) < 0.0015:
            return False
        centered = frame - np.mean(frame)
        correlation = np.correlate(centered, centered, mode="full")[len(centered) - 1:]
        lags = correlation[RATE // 400 - 1:RATE // 80 + 2]
        peaks = (lags[1:-1] > lags[:-2]) & (lags[1:-1] >= lags[2:])
        return bool(np.any(peaks & (lags[1:-1] > 0.40 * correlation[0])))


class EchoCanceller:
    """Overlap-save NLMS for a synchronized far-end capture source."""

    def __init__(self, size):
        self.size = size
        self.length = fft.next_fast_len(size + RATE // 5, real=True)
        self.memory = np.zeros(self.length, np.float32)
        self.weights = np.zeros(self.length // 2 + 1, np.complex64)
        self.power = np.ones(self.length // 2 + 1, np.float32) * 0.01

    def push(self, microphone, reference, adapt):
        self.memory[:-self.size] = self.memory[self.size:]
        self.memory[-self.size:] = reference
        spectrum = fft.rfft(self.memory)
        estimate = fft.irfft(self.weights * spectrum, self.length)[-self.size:]
        diff = microphone - estimate
        self.power *= 0.85
        self.power += 0.15 * np.abs(spectrum) ** 2
        if adapt and rms(reference) > 0.004:
            error = np.pad(diff, (self.length - self.size, 0))
            update = fft.irfft(spectrum.conj() * fft.rfft(error) / (self.power + 0.05), self.length)
            update[self.length - self.size:] = 0
            self.weights = 0.999 * self.weights + 0.18 * fft.rfft(update)
        return diff if rms(diff) <= 1.2 * rms(microphone) else microphone


class SampleDelay:
    def __init__(self, samples, dtype):
        self.memory = np.zeros(samples, dtype=dtype)

    def push(self, samples):
        if not len(self.memory):
            return samples
        combined = np.concatenate((self.memory, samples))
        count = len(samples)
        self.memory[:] = combined[count:]
        return combined[:count]


class VoiceOutput:
    def __init__(self, rate, model_delay, input_delay=0):
        self.resampler = StreamResampler(RATE, rate)
        self.delay = model_delay / RATE + input_delay + self.resampler.delay
        self.original = SampleDelay(round(self.delay * rate), np.float32)
        self.decisions = SampleDelay(round(self.resampler.delay * rate), bool)
        self.fade_length = max(1, rate // 200)
        self.fade_position = 0
        self.release = max(1, rate // 500)
        self.release_position = self.release
        self.previous_difference = 0.0
        self.aligned_input = None

    def apply(self, isolated, original, direct):
        wet = self.resampler.push(isolated).copy()
        dry = self.original.push(original)
        self.aligned_input = dry
        if direct is None:
            decision = np.zeros(len(dry), dtype=bool)
        else:
            indices = np.arange(len(dry)) * len(direct) // len(dry)
            decision = direct[indices]
        decision = self.decisions.push(decision)
        if not np.any(decision) and self.release_position == self.release:
            return wet
        edges = np.r_[0, np.flatnonzero(decision[:-1] != decision[1:]) + 1, len(decision)]
        for start, end in zip(edges[:-1], edges[1:]):
            count = end - start
            if decision[start]:
                difference = float(dry[end - 1] - wet[end - 1])
                end_fade = min(end, start + self.fade_length - self.fade_position)
                ramp = (self.fade_position + np.arange(1, end_fade - start + 1)) / self.fade_length
                wet[start:end_fade] += (dry[start:end_fade] - wet[start:end_fade]) * ramp
                self.fade_position = min(self.fade_length, self.fade_position + count)
                self.previous_difference = difference * (self.fade_position / self.fade_length)
                wet[end_fade:end] = dry[end_fade:end]
                self.release_position = 0
            else:
                self.fade_position = 0
                end_fade = min(end, start + self.release - self.release_position)
                # Use the previous offset alone while switching back to isolation.
                ramp = 1 - (self.release_position + np.arange(1, end_fade - start + 1)) / self.release
                wet[start:end_fade] += self.previous_difference * ramp
                self.release_position = min(self.release, self.release_position + count)
        return wet


class VoiceEffect:
    def __init__(self, rate):
        self.rate = rate
        self.span = round(rate * 0.04)
        self.robot_taps = (round(rate * 0.0018), round(rate * 0.0033))
        self.echo_taps = (round(rate * 0.095), round(rate * 0.190))
        self.history = np.zeros(max(self.echo_taps[-1], self.span + VOICE_TONE_TAPS + 1), np.float32)
        self.fade = max(1, round(rate * 0.012))
        self.current = self.previous = "off"
        self.remaining = 0
        self.position = 0
        self.delay_ms = 0.0
        self.mix = None
        self.pitch = LivePitch(rate, self.span)

    def apply(self, samples, effect, pitch_shift=0, strength=100):
        source = np.concatenate((self.history, samples))
        self.history[:] = source[-len(self.history):]
        if effect != self.current:
            self.previous, self.current = self.current, effect
            self.remaining = self.fade
        self.delay_ms = 0.0
        if effect in VOICE_STYLES or effect in ("low", "high"):
            self.delay_ms = self.span / self.rate * 500
            if effect in VOICE_STYLES:
                self.delay_ms += (VOICE_TONE_TAPS - 1) / self.rate * 500
        elif effect == "radio":
            self.delay_ms = (len(radio_band(self.rate)) - 1) / self.rate * 500
        if effect == "off" and not self.remaining:
            self.position += len(samples)
            self.mix = strength / 100
            result = self.pitch.apply(samples, pitch_shift)
            self.delay_ms += self.pitch.delay_ms
            return result

        offsets = np.arange(len(samples))
        rendered = self.render(source, offsets, effect)
        if self.remaining:
            count = min(self.remaining, len(samples))
            previous = self.render(source, offsets[:count], self.previous)
            weight = (self.fade - self.remaining + offsets[:count] + 1) / self.fade
            rendered[:count] = previous * (1 - weight) + rendered[:count] * weight
            self.remaining -= count
        self.position += len(samples)
        target = strength / 100
        self.mix = target if self.mix is None else self.mix
        if self.mix != 1 or target != 1:
            # A short ramp prevents a click when moving the effect-strength slider.
            step = np.exp(-(offsets + 1) / (self.rate * 0.012))
            mix = target + (self.mix - target) * step
            self.mix = target if abs(mix[-1] - target) < 1e-5 else float(mix[-1])
            rendered = (samples + mix * (rendered - samples)).astype(np.float32)
            if not target and not self.mix:
                self.delay_ms = 0
        result = self.pitch.apply(rendered, pitch_shift)
        self.delay_ms += self.pitch.delay_ms
        return result

    def render(self, source, offsets, effect):
        index = len(self.history) + offsets
        if effect == "off":
            return source[index]
        if effect == "robot":
            clean = source[index]
            short, long = self.robot_taps
            metallic = 0.35 * clean + 0.10 * source[index - short] - 0.04 * source[index - long]
            carrier = np.cos((2 * np.pi * 67 / self.rate) * (self.position + offsets))
            return (0.72 * clean + carrier * metallic).astype(np.float32)
        if effect == "radio":
            kernel = radio_band(self.rate)
            band = np.convolve(source[index[0] - len(kernel) + 1:index[-1] + 1], kernel, mode="valid")
            return (0.32 * np.tanh(5 * band)).astype(np.float32)
        if effect == "overdrive":
            clean = source[index]
            return (0.38 * np.tanh(8 * clean) + 0.18 * clean).astype(np.float32)
        if effect == "echo":
            first, second = self.echo_taps
            return 0.72 * source[index] + 0.38 * source[index - first] + 0.20 * source[index - second]
        if effect == "chorus":
            phase = (2 * np.pi * 0.8 / self.rate) * (self.position + offsets)
            delay = (0.012 + 0.005 * np.sin(phase)) * self.rate
            cursor = index - delay
            left = cursor.astype(np.intp)
            doubled = source[left] + (cursor - left) * (source[left + 1] - source[left])
            return (0.68 * source[index] + 0.45 * doubled).astype(np.float32)

        style = VOICE_STYLES.get(effect)
        if style is not None:
            # Filter the retained history so the color and pitch stay continuous across audio blocks.
            start = len(self.history) - self.span - VOICE_TONE_TAPS - 1
            source = np.convolve(source[start:index[-1] + 1], voice_tone(self.rate, effect), mode="full")
            index = index - start
        semitones = style.semitones if style is not None else {"low": -4, "high": 4}[effect]
        ratio = 2 ** (semitones / 12)
        phase = ((self.position + offsets) * ((1 - ratio) / self.span)) % 1.0
        return pitch_taps(source, index, phase, self.span)


def pitch_taps(source, index, phase, span):
    # Overlapping delay taps crossfade when each tap wraps.
    weight = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    taps = []
    for offset in (phase, (phase + 0.5) % 1.0):
        cursor = index - 1 - offset * span
        left = cursor.astype(np.intp)
        fraction = cursor - left
        taps.append(source[left] * (1 - fraction) + source[left + 1] * fraction)
    return (taps[0] * weight + taps[1] * (1 - weight)).astype(np.float32)


class LivePitch:
    def __init__(self, rate, span):
        self.rate = rate
        self.span = span
        self.history = np.zeros(span + 2, np.float32)
        self.semitones = 0.0
        self.phase = 0.0
        self.delay_ms = 0.0

    def apply(self, samples, target):
        source = np.concatenate((self.history, samples))
        self.history[:] = source[-len(self.history):]
        if target == 0 and self.semitones == 0:
            self.delay_ms = 0.0
            return samples
        positions = np.arange(len(samples))
        weights = np.exp(-(positions + 1) / (self.rate * 0.018))
        semitones = target + (self.semitones - target) * weights
        self.semitones = target if abs(semitones[-1] - target) < 1e-4 else float(semitones[-1])
        phases = (self.phase + np.cumsum((1 - np.exp2(semitones / 12)) / self.span)) % 1.0
        self.phase = float(phases[-1])
        shifted = pitch_taps(source, len(self.history) + positions, phases, self.span)
        blend = np.minimum(np.abs(semitones) * 2, 1)
        self.delay_ms = self.span * 500 / self.rate
        return (samples + blend * (shifted - samples)).astype(np.float32)
