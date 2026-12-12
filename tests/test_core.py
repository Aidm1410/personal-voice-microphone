import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from voice_isolation.audio import (
    AudioDisconnected, AudioEngine, Device, OutputMonitor, Telemetry, corresponding_input, open_cable_output, select,
)
from voice_isolation.diagnostics import reference_metrics, si_sdr
from voice_isolation.dsp import RATE, EchoCanceller, NoiseSuppressor, StreamResampler, VoiceEffect, VoiceOutput, rms
from voice_isolation.effect_access import EffectAccess, VERIFIER_NAME, create_code
from voice_isolation.hotkeys import hotkey_bindings
from voice_isolation.inference import BufferedInference
from voice_isolation.models import available_profiles, load_profile, save_profile, validate_vectors
from voice_isolation.settings import VOICE_EFFECTS, VOICE_STYLES, Settings
from voice_isolation.ui import SoundHistory


@pytest.mark.parametrize("source,destination", [(48000, RATE), (RATE, 44100), (44100, RATE), (RATE, 32000)])
def test_resampler_matches_continuous_input(source, destination):
    rng = np.random.default_rng(42)
    audio = rng.normal(size=source // 10).astype(np.float32)
    continuous = StreamResampler(source, destination).push(audio)
    streaming = StreamResampler(source, destination)
    split = np.split(audio, [517, 1300])
    np.testing.assert_allclose(np.concatenate([streaming.push(part) for part in split]), continuous, atol=1e-6)
    assert len(continuous) == destination // 10


@pytest.mark.parametrize("rate", [16000, 32000, 44100, 48000])
def test_direct_output_preserves_original_samples_and_stops_on_isolation(rate):
    size = rate // 50
    model_size = RATE // 50
    source = (0.2 * np.sin(2 * np.pi * 8900 * np.arange(size * 6) / rate)).astype(np.float32)
    down = StreamResampler(rate, RATE)
    output = VoiceOutput(rate, model_size, down.delay)
    isolated = np.zeros(model_size, dtype=np.float32)
    direct = np.ones(model_size, dtype=bool)
    filtered = []
    for index, original in enumerate(source.reshape(-1, size)):
        filtered.append(output.apply(isolated, original, direct if index < 4 else None))
    rendered = np.concatenate(filtered)
    delay = round(output.delay * rate)
    np.testing.assert_array_equal(rendered[size * 2:size * 4], source[size * 2 - delay:size * 4 - delay])
    assert np.all(rendered[size * 5:] == 0)


@pytest.mark.skipif(sys.platform != "win32", reason="Requires Windows DPAPI")
def test_effect_activation_survives_restart_and_requires_matching_verifier(tmp_path):
    code, verifier = create_code()
    assert not EffectAccess.load(tmp_path).activate(code)
    verifier_path = tmp_path / VERIFIER_NAME
    verifier_path.write_text(verifier, encoding="ascii")
    access = EffectAccess.load(tmp_path)
    assert not access.is_active()
    assert not access.activate("wrong code")
    assert not access.path.exists()
    assert access.activate("\t" + code.lower().replace("-", " ") + "\r\n")
    stored = access.path.read_text(encoding="ascii")
    assert code not in stored and verifier not in stored
    assert EffectAccess.load(tmp_path).is_active()
    verifier_path.write_text(create_code()[1], encoding="ascii")
    assert not EffectAccess.load(tmp_path).is_active()


def test_profile_roundtrip_and_invalid_samples(tmp_path):
    path = Path(tmp_path) / "profile.json"
    original = np.random.default_rng(0).normal(size=(3, 256)).astype(np.float32)
    save_profile(original, path)
    np.testing.assert_array_equal(load_profile(path), original)
    for values in (np.zeros((1, 256)), np.ones((2, 255)), np.full((1, 256), np.nan)):
        with pytest.raises(ValueError):
            validate_vectors(values)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="заново"):
        load_profile(path)


def test_named_profiles_leave_legacy_profile_intact_and_use_compatible_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_isolation.models.PROFILE", tmp_path / "voice-profile.json")
    identifier = "f" * 32
    vectors = np.random.default_rng(1).normal(size=(2, 192)).astype(np.float32)
    save_profile(vectors, precision="wesep")
    save_profile(vectors * 2, precision="wesep", identifier=identifier, name="Второй микрофон")
    save_profile(vectors * 3, precision="wesep", identifier=identifier)
    assert available_profiles("wesep") == {"": "Основной", identifier: "Второй микрофон"}
    assert available_profiles("int8") == {}
    np.testing.assert_array_equal(load_profile(precision="wesep"), vectors)
    np.testing.assert_array_equal(load_profile(precision="wesep", identifier=identifier), vectors * 3)
    with pytest.raises(ValueError):
        load_profile(precision="wesep", identifier="../invalid")


@pytest.mark.parametrize("effect", tuple(VOICE_EFFECTS)[1:])
def test_voice_effect_changes_stream_and_recovers_original(effect):
    source = (0.2 * np.sin(2 * np.pi * 200 * np.arange(RATE) / RATE)).astype(np.float32)
    stream = VoiceEffect(RATE)
    np.testing.assert_array_equal(stream.apply(source[:320], "off"), source[:320])
    output = np.concatenate([stream.apply(part, effect) for part in np.split(source[320:], 49)])
    reference = VoiceEffect(RATE)
    reference.apply(source[:320], "off")
    np.testing.assert_allclose(output, reference.apply(source[320:], effect), atol=1e-7)
    assert np.isfinite(output).all()
    assert rms(output - source[320:]) > (0.03 if effect in ("robot", "echo", "chorus") else 0.08)
    result = stream.apply(source[:320], "off")
    np.testing.assert_array_equal(result[stream.fade:], source[stream.fade:320])


def test_robot_retains_voice_fundamental_and_adds_metallic_sidebands():
    frequency = 240
    source = (0.2 * np.sin(2 * np.pi * frequency * np.arange(RATE * 2) / RATE)).astype(np.float32)
    effect = VoiceEffect(RATE)
    rendered = effect.apply(source, "robot")[-RATE:]
    spectrum = np.abs(np.fft.rfft(rendered))
    assert np.argmax(spectrum) == frequency
    assert np.isclose(spectrum[frequency] / (0.2 * RATE / 2), 0.72, atol=0.01)
    assert min(spectrum[frequency - 67], spectrum[frequency + 67]) > 0.14 * spectrum[frequency]


def test_voice_styles_shape_pitch_and_use_distinct_timbres():
    frequency = 150
    rate = 48000
    time = np.arange(rate * 2) / rate
    source = (0.15 * np.sin(2 * np.pi * frequency * time) + 0.05 * np.sin(2 * np.pi * 2400 * time)).astype(np.float32)
    fingerprints = []
    for name, style in VOICE_STYLES.items():
        processor = VoiceEffect(rate)
        output = processor.apply(source, name)[-rate:]
        spectrum = np.abs(np.fft.rfft(output * np.hanning(rate)))
        expected = frequency * 2 ** (style.semitones / 12)
        assert abs(np.argmax(spectrum[:500]) - expected) < 10
        assert 20 < processor.delay_ms < 24
        fingerprints.append(np.linalg.norm(spectrum[1400:5000]) / np.linalg.norm(spectrum[:500]))
    assert min(abs(a - b) for i, a in enumerate(fingerprints) for b in fingerprints[i + 1:]) > 0.01


def test_hotkeys_validate_duplicates_and_support_single_keys():
    assert hotkey_bindings({"robot": "F8", "off": "Ctrl+Alt+F10"}) == {
        "robot": (0x4000, 0x77), "off": (0x4003, 0x79),
    }
    with pytest.raises(ValueError, match="уже назначено"):
        hotkey_bindings({"robot": "F8", "off": "F8"})
    with pytest.raises(ValueError, match="F12"):
        hotkey_bindings({"villain": "F12"})


def test_voice_sliders_apply_without_restarting_the_effect():
    section = (0.2 * np.sin(2 * np.pi * 240 * np.arange(RATE) / RATE)).astype(np.float32)
    effects = VoiceEffect(RATE)
    np.testing.assert_array_equal(effects.apply(section, "robot", 0, 0), section)
    processed = effects.apply(section, "robot", 0, 100)[-RATE // 2:]
    assert rms(processed - section[-RATE // 2:]) > 0.04
    shifted = effects.apply(section, "off", 7, 100)[-RATE // 2:]
    bins = np.abs(np.fft.rfft(shifted * np.hanning(len(shifted))))
    frequency = np.argmax(bins) * RATE / len(shifted)
    assert abs(frequency - 240 * 2 ** (7 / 12)) < 12


def test_preset_and_settings_validation(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_isolation.settings.DATA", tmp_path)
    settings = Settings()
    settings.use_preset("Игровой")
    settings.sample_rate = 5
    settings.gain_db = 100
    settings.save()
    actual = Settings.load()
    assert actual.block_ms == 10 and actual.threads == 2
    assert actual.sample_rate == 48000 and actual.gain_db == 24 and actual.bypass
    actual.bypass = False
    actual.save()
    assert not Settings.load().bypass


def test_filter_hotkey_migrates_without_overwriting_existing_or_cleared_bindings(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_isolation.settings.DATA", tmp_path)
    for existing, expected in (("F8", "Ctrl+Alt+F8"), ("Alt+Ctrl+F8", "")):
        Settings(hotkeys={"robot": existing}).save()
        assert Settings.load().hotkeys == {"robot": existing, "filter": expected, "overlay": "Alt+T"}
    Settings(hotkeys={"filter": "", "radio": "Alt+T"}).save()
    assert Settings.load().hotkeys["overlay"] == ""
    Settings(hotkeys={"filter": "", "overlay": ""}).save()
    assert hotkey_bindings(Settings.load().hotkeys) == {}


def test_overlay_averages_a_rolling_window_across_a_counter_reset():
    history = SoundHistory()
    history.add(0, Telemetry(state="on", owner=0.1, latency_ms=900, attenuation_db=30))
    assert history.averages() == (None, None, None, None)
    history.add(2, Telemetry(state="on", owner=0.8, latency_ms=200, attenuation_db=10, xruns=20))
    history.add(5, Telemetry(latency_ms=300, xruns=35))
    history.add(7.5, Telemetry(xruns=3))
    assert history.averages() == pytest.approx((3.1, 10, 250, 0.8))
    history.add(13, Telemetry(xruns=3))
    assert history.averages() == (0, None, None, None)


def test_audio_routing_does_not_fall_back_from_explicit_device():
    physical = Device(5, "Microphone", 1, 0, 48000)
    cable = Device(6, "CABLE Input (VB-Audio)", 0, 2, 48000)
    recording = Device(7, "Personal Voice Microphone", 2, 0, 48000)
    entries = [physical, cable, recording]
    assert select(entries, "", 7, "inputs", False) == physical
    assert select(entries, "Headset", 5, "inputs", False) is None
    assert select(entries, "", -1, "outputs", True) == cable
    assert corresponding_input(cable, entries) == recording


def test_noise_suppression_reduces_steady_noise_and_preserves_a_louder_signal():
    time = np.arange(3 * RATE) / RATE
    noise = (np.random.default_rng(42).normal(0, .002, len(time)) + .004 * np.sin(2 * np.pi * 97 * time)).astype(np.float32)
    voice = (.06 * np.sin(2 * np.pi * 180 * time)).astype(np.float32)
    voice[:2 * RATE] = 0
    source = voice + noise
    model = NoiseSuppressor(RATE)
    output = np.concatenate([model.push(block) for block in source.reshape(-1, 320)])[model.delay:]
    assert model.delay == RATE // 100
    assert rms(output[RATE:2 * RATE - 320]) < 0.5 * rms(noise[RATE:2 * RATE - 320])
    assert rms(output[2 * RATE + 320:]) > 0.9 * rms(voice[2 * RATE + 320:])


@pytest.mark.parametrize("rate", (16000, 32000, 44100, 48000))
@pytest.mark.parametrize("isolation", (False, True))
def test_noise_suppression_keeps_a_brief_voiced_sound_below_vad_threshold(rate, isolation):
    length = round(rate * 0.045)
    time = np.arange(length) / rate
    voice = (0.012 * np.sin(2 * np.pi * 140 * time) * np.hanning(length)).astype(np.float32)
    source = np.pad(voice, (rate, rate + (-length) % (rate // 100)))
    vad = SimpleNamespace(probability=0.0, push=lambda samples: [])
    model = NoiseSuppressor(rate, vad)
    output = np.concatenate([model.push(block, isolation=isolation) for block in source.reshape(-1, rate // 100)])
    start = rate + model.delay
    minimum = 0.90 if isolation else 0.75
    assert rms(output[start:start + length]) > minimum * rms(voice)


def test_buffered_inference_drops_stale_inputs_and_keeps_latest_on_overload():
    started, release = Event(), Event()

    def process(block):
        started.set()
        release.wait(5)
        return block, 0.0, 0.0

    separator = SimpleNamespace(budget_ms=10, delay=0, provider="CPU", direct=None, reset=lambda: None, process=process)
    worker = BufferedInference(separator, 10)
    block = np.ones(160, dtype=np.float32)
    try:
        worker.process(block)
        assert started.wait(2)
        for _ in range(worker.inbox.maxsize):
            worker.process(block)
        fresh = block * 0.5
        out, _, _ = worker.process(fresh)
        assert not out.any()
        assert worker.queue_full == 1
        assert worker.deadline_missed > 0
        epoch, index, pending = worker.inbox.get_nowait()
        assert (epoch, index) == (worker.epoch, 0)
        assert pending is fresh and worker.inbox.empty()
    finally:
        release.set()
        worker.close()


@pytest.mark.parametrize("requested,supports_exclusive", [(None, True), (True, True), (True, False)])
def test_virtual_cable_uses_shared_output_by_default_and_allows_exclusive(monkeypatch, requested, supports_exclusive):
    import sounddevice as sd

    opened = []
    shared = object()

    @contextmanager
    def active():
        yield object()

    def output_stream(*, callback, extra_settings):
        exclusive = extra_settings is True
        if exclusive and not supports_exclusive:
            raise sd.PortAudioError("Exclusive audio unavailable")
        opened.append(exclusive)
        return active()

    monkeypatch.setattr("voice_isolation.audio.stream_options", lambda *args: {"extra_settings": shared})
    monkeypatch.setattr("voice_isolation.audio.sd.WasapiSettings", lambda *, exclusive: exclusive)
    monkeypatch.setattr("voice_isolation.audio.sd.OutputStream", output_stream)
    cable = Device(2, "CABLE Input", 0, 2, RATE)
    requested = Settings().cable_exclusive_opt_in if requested is None else requested
    with ExitStack() as streams:
        _, exclusive = open_cable_output(streams, cable, RATE, 320, None, requested)
    assert exclusive == (requested and supports_exclusive)
    assert opened == [exclusive]


def test_previous_shared_audio_default_is_restored_for_existing_config(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_isolation.settings.DATA", tmp_path)
    (tmp_path / "settings.json").write_text('{"cable_exclusive": true, "effect": "robot"}', encoding="utf-8")
    settings = Settings.load()
    assert not settings.cable_exclusive_opt_in
    assert settings.effect == "robot"
    settings.cable_exclusive_opt_in = True
    settings.save()
    assert Settings.load().cable_exclusive_opt_in


@pytest.mark.parametrize("output_frames,filtered,loading,refill", [
    (320, False, False, False), (319, False, False, False), (320, True, False, False), (320, True, True, False),
    (320, False, False, True),
])
def test_audio_delivery_ignores_adc_clock_age_and_restarts_a_stalled_output(
    monkeypatch, caplog, output_frames, filtered, loading, refill,
):
    tick = 1.0
    size = 320
    source = np.full((size, 1), 0.125, dtype=np.float32)
    outgoing = np.zeros_like(source)
    startup_packets = []
    refill_packets = []
    timing = SimpleNamespace(currentTime=1.0, inputBufferAdcTime=0.75, outputBufferDacTime=1.0)
    status = SimpleNamespace(input_overflow=False, output_underflow=False)

    @contextmanager
    def input_stream(callback, **kwargs):
        nonlocal capture
        capture = callback
        capture(source, size, timing, status)
        yield SimpleNamespace(active=True)

    @contextmanager
    def output_stream(callback, **kwargs):
        nonlocal playback
        playback = callback
        yield SimpleNamespace(active=True)

    class Engine(AudioEngine):
        @property
        def telemetry(self):
            return self._telemetry

        @telemetry.setter
        def telemetry(self, value):
            nonlocal tick
            self._telemetry = value
            if value.state == "loading":
                playback(outgoing, size, timing, status)
                startup_packets.append(outgoing.copy())
                capture(source, size, timing, status)
            elif value.state in ("bypass", "on"):
                playback(outgoing, output_frames, timing, status)
                if refill and len(refill_packets) < 2:
                    refill_packets.append(outgoing.copy())
                    if len(refill_packets) == 1:
                        playback(outgoing, size, timing, status)
                    capture(source, size, timing, status)
                    return
                if output_frames == size:
                    self.stop()
                else:
                    tick += 0.55
                    capture(source, size, timing, status)

    capture = playback = None
    monkeypatch.setattr("voice_isolation.audio.time", SimpleNamespace(perf_counter=lambda: tick))
    monkeypatch.setattr("voice_isolation.audio.devices", lambda **kwargs: (
        [Device(1, "Mic", 1, 0, RATE), Device(2, "CABLE Input", 0, 1, RATE)], 1, 2,
    ))
    monkeypatch.setattr("voice_isolation.audio.stream_options", lambda *args: {})
    monkeypatch.setattr("voice_isolation.audio.sd.InputStream", input_stream)
    monkeypatch.setattr("voice_isolation.audio.sd.OutputStream", output_stream)
    monkeypatch.setattr("voice_isolation.audio.OutputMonitor", lambda *args: SimpleNamespace(
        thread=SimpleNamespace(start=lambda: None), relay=lambda *args: None, close=lambda: None,
    ))
    engine = Engine()
    engine.set_mode(filtered, False, not filtered)
    settings = Settings(sample_rate=RATE)
    separator = SimpleNamespace(
        delay=0, provider="Test", reset=lambda: None,
        process=lambda samples: (samples * 0.25, 1.0, 0.0),
    ) if filtered else None
    if output_frames == size:
        if loading:
            preparation = iter((None, separator))
            engine._streams(settings, None, False, lambda: next(preparation))
            assert len(startup_packets) == 1
            assert not np.any(startup_packets[0])
        else:
            engine._streams(settings, separator, False)
        if refill:
            np.testing.assert_array_equal(refill_packets[0], source)
            assert not np.any(refill_packets[1])
            assert "очередь выхода опустела 1" in caplog.text
        np.testing.assert_array_equal(outgoing, source * (0.25 if filtered else 1))
        if filtered:
            assert engine.telemetry.attenuation_db == pytest.approx(12.04, abs=0.01)
        else:
            assert engine.telemetry.attenuation_db is None
    else:
        with pytest.raises(AudioDisconnected, match="VB-CABLE"):
            engine._streams(settings, None, False)
        assert not np.any(outgoing)


def test_output_monitor_only_plays_current_unmuted_output():
    engine = AudioEngine()
    monitor = OutputMonitor(engine, [], -1, RATE, 320)
    engine.set_mode(True, False, False)
    engine.set_monitor("Headphones")
    monitor.connected = engine._monitor_request
    payload = np.linspace(-0.2, 0.2, 320, dtype=np.float32)
    rendered = np.empty((320, 2), dtype=np.float32)
    monitor.relay(engine._mode[0] - 1, payload * 0.5)
    monitor.relay(engine._mode[0], payload)
    monitor.play(rendered, len(payload), None, None)
    np.testing.assert_array_equal(rendered, np.column_stack((payload, payload)))
    monitor.relay(engine._mode[0], payload)
    engine.set_mode(True, True, False)
    monitor.play(rendered, len(payload), None, None)
    assert not np.any(rendered)
    engine.set_mode(True, False, False)
    monitor.relay(engine._mode[0], payload)
    engine.set_monitor("Other headphones")
    monitor.play(rendered, len(payload), None, None)
    assert not np.any(rendered)


def test_si_sdr_and_absent_target_metrics():
    generator = np.random.default_rng(12)
    owner = generator.normal(0, 0.08, RATE * 2).astype(np.float32)
    owner[RATE:] = 0
    other = generator.normal(0, 0.06, len(owner)).astype(np.float32)
    assert si_sdr(owner * 0.4, owner) > 70
    assert si_sdr(owner, np.zeros_like(owner)) is None
    report = reference_metrics(owner + other, owner * 0.9, owner, other)
    assert report["Улучшение SI-SDR, дБ"] > 50
    assert report["Подавление без владельца, дБ"] > 50
    assert report["Утечки в 50 мс окнах, %"] == 0


def test_echo_canceller_learns_delayed_reference():
    block = 320
    reference = np.random.default_rng(1).normal(0, 0.12, block * 300).astype(np.float32)
    microphone = np.pad(reference[:-240], (240, 0)) * 0.45
    echo = EchoCanceller(block)
    chunks = [echo.push(microphone[i:i + block], reference[i:i + block], True) for i in range(0, len(reference), block)]
    assert rms(np.concatenate(chunks[-20:])) < 0.6 * rms(microphone[-20 * block:])
