import os
from pathlib import Path

import numpy as np
import pytest

from voice_isolation.diagnostics import evaluate, read_audio
from voice_isolation.dsp import RATE, rms
from voice_isolation.models import Enrollment, create_noise_suppressor, create_separator, model_ready
from voice_isolation.settings import Settings


@pytest.fixture(scope="module", params=("wesep", "int8"))
def real_data(request):
    model_dir = Path(os.environ.get("PVM_TEST_MODELS", "build/models"))
    samples = Path(os.environ.get("PVM_TEST_AUDIO", "build/samples"))
    precision = request.param
    if not model_ready(precision, model_dir) or not (samples / "spk1_snt2.wav").is_file():
        pytest.skip("Требуются реальные веса и отдельные речевые образцы SpeechBrain")
    enrollment = read_audio(samples / "spk1_snt1.wav")
    target = read_audio(samples / "spk1_snt2.wav")
    other = read_audio(samples / "spk2_snt1.wav")
    analyzer = Enrollment(model_dir, precision)
    vector = analyzer.embed(enrollment)[None]
    return model_dir, precision, vector, target, other


def test_true_separation_and_target_absence(real_data):
    folder, precision, vectors, owner, other = real_data
    own = np.pad(owner, (0, RATE * 2))
    interference = np.resize(other, len(own)) * 0.8
    result = evaluate(Settings(model=precision, threads=4, compute="CPU"), vectors, own + interference, own, interference, folder)
    assert result.filtered.shape == own.shape
    assert result.report["Улучшение SI-SDR, дБ"] > 1.0
    assert result.report["Подавление без владельца, дБ"] > 8.0


def test_silence_survives_stream_reset(real_data):
    folder, precision, vectors, owner, _ = real_data
    separator = create_separator(Settings(model=precision, threads=4, compute="CPU"), vectors, folder)
    for idx in range(0, RATE, 320):
        separator.process(owner[idx:idx + 320])
    separator.reset()
    for _ in range(8):
        result, owner_probability, other = separator.process(np.zeros(320, dtype=np.float32))
        assert np.max(np.abs(result)) < 1e-5 and owner_probability < 0.5 and other < 0.5


def test_enrollment_accepts_solo_and_rejects_overlap(real_data):
    folder, precision, _, _, other = real_data
    samples = Path(os.environ.get("PVM_TEST_AUDIO", "build/samples"))
    solo = np.resize(read_audio(samples / "spk1_snt1.wav"), RATE * 8)
    competing = np.resize(other, len(solo))
    enrollment = Enrollment(folder, precision)
    vector = enrollment.analyze(solo, [])
    assert vector.size in (192, 256)
    with pytest.raises(ValueError, match="одновременная речь|несколько говорящих|разные голоса"):
        enrollment.analyze(solo + competing * 0.8, [])


@pytest.mark.parametrize("real_data", ["wesep"], indirect=True)
def test_wesep_indicators_distinguish_quiet_owner_from_other_speaker(real_data):
    folder, precision, vectors, owner, other = real_data
    settings = Settings(model=precision, compute="CPU")
    settings.use_preset("Максимальное качество")
    separator = create_separator(settings, vectors, folder)
    size = RATE * settings.block_ms // 1000
    warmup = RATE // 2 // size

    def play(samples):
        separator.reset()
        samples = samples[:len(samples) // size * size]
        blocks = [separator.process(block) for block in samples.reshape(-1, size)][warmup:]
        audio, matches, others = zip(*blocks)
        return np.concatenate(audio), np.median(matches), np.median(others)

    target_audio, owner_match, own_residual = play(owner * 0.35)
    other_audio, wrong_match, foreign_activity = play(np.resize(other, len(owner)) * 0.6)
    assert owner_match > 0.6 and own_residual < 0.25
    assert foreign_activity > 0.65 and wrong_match < 0.20
    assert rms(target_audio) > 4 * rms(other_audio)


@pytest.mark.parametrize("real_data", ["wesep"], indirect=True)
def test_wesep_preserves_solo_voice_and_background_without_relaying_foreign_speech(real_data):
    folder, precision, vectors, owner, other = real_data
    settings = Settings(model=precision, compute="CPU")
    settings.use_preset("Максимальное качество")
    background = np.random.default_rng(42).normal(0, 0.004, len(owner)).astype(np.float32)
    room_tone = np.convolve(background, np.ones(31, dtype=np.float32) / 31, mode="same")
    solo = owner + room_tone
    result = evaluate(settings, vectors, solo, folder=folder)
    exact = result.filtered == solo
    assert rms(np.where(exact, 0, solo)) < 0.23 * rms(solo)
    result = evaluate(settings, vectors, background, folder=folder)
    assert np.mean(result.filtered == background) > 0.8
    other = np.resize(other, len(owner)) * 0.6
    for samples in (other, owner + other):
        result = evaluate(settings, vectors, samples, folder=folder)
        assert not np.any((np.abs(samples) > 0.002) & (result.filtered == samples))


@pytest.mark.parametrize("real_data", ["wesep"], indirect=True)
def test_wesep_starts_separation_before_waiting_for_the_voice_decision(real_data, monkeypatch):
    folder, precision, vectors, _, _ = real_data
    settings = Settings(model=precision, compute="CPU")
    settings.use_preset("Игровой")
    separator = create_separator(settings, vectors, folder)
    window = separator.hop + separator.lookahead
    calls = []

    def separate(samples):
        calls.append(len(samples))
        return samples.copy()

    monkeypatch.setattr(separator, "separate", separate)
    block = np.full(window, 0.02, np.float32)
    rendered, _, _ = separator.process(block)
    assert calls == [separator.context + window]
    assert not np.any(rendered)
    assert window < separator.delay


@pytest.mark.parametrize("real_data", ["wesep"], indirect=True)
def test_wesep_preserves_brief_isolated_vocalizations(real_data):
    folder, precision, vectors, owner, _ = real_data
    settings = Settings(model=precision, compute="CPU")
    settings.use_preset("Игровой")
    size = RATE // 5
    speech = owner[RATE:RATE * 3 // 2]
    start = max(range(0, len(speech) - size, 80), key=lambda index: rms(speech[index:index + size]))
    vowel = speech[start:start + size].copy() * 0.6
    time = np.arange(size) / RATE
    hum = (0.014 * np.sin(2 * np.pi * 155 * time) + 0.004 * np.sin(2 * np.pi * 310 * time)).astype(np.float32)
    fade = np.linspace(0, 1, RATE // 100, dtype=np.float32)
    for burst in (vowel, hum):
        burst[:len(fade)] *= fade
        burst[-len(fade):] *= fade[::-1]
    audio = np.concatenate((np.zeros(RATE, np.float32), vowel, np.zeros(RATE, np.float32), hum))
    result = evaluate(settings, vectors, audio, folder=folder)
    for start, burst in ((RATE, vowel), (RATE * 2 + size, hum)):
        recovered = result.filtered[start:start + len(burst)]
        assert rms(recovered - burst) < 0.10 * rms(burst)


@pytest.mark.parametrize("real_data", ["wesep"], indirect=True)
def test_wesep_isolation_rejects_clicks_and_short_foreign_speech_in_pauses(real_data):
    folder, _, vectors, owner, other = real_data
    settings = Settings(compute="CPU", noise_suppression=True, noise_mode="voice")
    settings.use_preset("Игровой")
    length = RATE * 16 // 100
    offset = np.argmax(np.convolve(other ** 2, np.ones(length), mode="valid"))
    foreign = other[offset:offset + length] * np.hanning(length).astype(np.float32)
    click = (.24 * np.exp(-np.arange(100) / 17) * np.cos(np.arange(100) * 1.3)).astype(np.float32)
    source = np.zeros(3 * RATE + len(owner), np.float32)
    source[RATE:RATE + len(click)] = click
    source[2 * RATE:2 * RATE + len(foreign)] = foreign
    source[3 * RATE:] = owner

    result = evaluate(settings, vectors, source, folder=folder).filtered
    assert rms(result[RATE:RATE + len(click)]) < 0.03 * rms(click)
    assert rms(result[2 * RATE:2 * RATE + len(foreign)]) < 0.15 * rms(foreign)
    assert rms(result[3 * RATE:]) > 0.80 * rms(owner)


@pytest.mark.parametrize("real_data", ["wesep"], indirect=True)
@pytest.mark.parametrize("isolation, pause_limit", [(False, 0.18), (True, 0.12)])
def test_noise_suppression_softens_clicks_and_preserves_speech(real_data, isolation, pause_limit):
    _, _, _, speech, _ = real_data
    noise = np.random.default_rng(42).normal(0, .001, 2 * RATE).astype(np.float32)
    click = (.24 * np.exp(-np.arange(80) / 14) * np.cos(np.arange(80) * 1.3)).astype(np.float32)
    for offset in (RATE // 4, RATE // 2, RATE):
        noise[offset:offset + len(click)] += click
    source = np.concatenate((noise, speech, np.zeros(RATE, np.float32)))
    source = np.pad(source, (0, (-len(source)) % 160))

    def render(samples):
        processor = create_noise_suppressor(RATE)
        assert processor.delay == 7 * RATE // 100
        return np.concatenate([
            processor.push(block, isolation=isolation) for block in samples.reshape(-1, 160)
        ])[processor.delay:]

    filtered = render(source)
    assert rms(filtered[:2 * RATE]) < pause_limit * rms(noise)
    assert rms(filtered[2 * RATE:2 * RATE + len(speech)]) > 0.9 * rms(speech)
    offset = 2 * RATE + RATE * 3 // 2 + 40
    section = slice(offset, offset + len(click))
    mixed = source.copy()
    mixed[section] += click
    assert rms(render(mixed)[section] - filtered[section]) < 0.8 * rms(click)
