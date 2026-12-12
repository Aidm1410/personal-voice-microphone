import ctypes
import logging
import threading
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, replace

import numpy as np
import sounddevice as sd

from .dsp import RATE, EchoCanceller, StreamResampler, VoiceEffect, VoiceOutput, dbfs, resample
from .inference import BufferedInference
from .models import create_noise_suppressor, create_separator, load_profile

LOG = logging.getLogger(__name__)
VIRTUAL_NAMES = ("vb-audio", "cable input", "cable output", "personal voice microphone")
SOFTWARE_AUDIO = ("steam streaming", "virtual audio", "obs virtual", "voicemeeter", "steelseries sonar", "nvidia broadcast")
DEVICE_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class Device:
    index: int
    name: str
    inputs: int
    outputs: int
    rate: int

    @property
    def virtual(self):
        name = self.name.casefold()
        return any(part in name for part in VIRTUAL_NAMES)

    @property
    def physical(self):
        return not self.virtual and not any(part in self.name.casefold() for part in SOFTWARE_AUDIO)


def devices(refresh=False):
    with DEVICE_LOCK:
        if refresh:
            # Rebuild the WASAPI snapshot after all PortAudio streams close.
            sd._terminate()
            sd._initialize()
        host = next((entry for entry in sd.query_hostapis() if entry["name"] == "Windows WASAPI"), None)
        if host is None:
            raise RuntimeError("Windows WASAPI недоступен")
        result = []
        for index in host["devices"]:
            entry = sd.query_devices(index)
            result.append(Device(index, entry["name"], entry["max_input_channels"], entry["max_output_channels"], round(entry["default_samplerate"])))
        return result, host["default_input_device"], host["default_output_device"]


def select(items, saved, default, direction, virtual=None):
    candidates = [item for item in items if getattr(item, direction) and (virtual is None or (item.virtual if virtual else item.physical))]
    if saved:
        return next((item for item in candidates if item.name == saved), None)
    return next((item for item in candidates if item.index == default), candidates[0] if candidates else None)


def stream_options(device, rate, size, channels):
    return {
        "device": device.index, "samplerate": rate, "blocksize": size, "channels": channels,
        "dtype": "float32", "latency": "low", "extra_settings": sd.WasapiSettings(auto_convert=True),
    }


def open_cable_output(streams, cable, rate, size, callback, exclusive):
    options = stream_options(cable, rate, size, min(2, cable.outputs))
    if exclusive:
        stream = None
        try:
            stream = sd.OutputStream(callback=callback, **{
                **options, "extra_settings": sd.WasapiSettings(exclusive=True),
            })
            output = streams.enter_context(stream)
        except sd.PortAudioError as exc:
            if stream is not None:
                stream.close()
            LOG.warning("Выделенный режим VB-CABLE недоступен. Используется общий режим: %s", exc)
        else:
            LOG.info("VB-CABLE открыт в выделенном режиме WASAPI")
            return output, True
    return streams.enter_context(sd.OutputStream(callback=callback, **options)), False


def mono(data):
    return np.mean(data, axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0].copy()


def record(name, seconds=8, rate=48000):
    found, default, _ = devices()
    microphone = select(found, name, default, "inputs", False)
    if microphone is None:
        raise RuntimeError("Выбранный физический микрофон недоступен")
    step = rate // 50
    with sd.InputStream(**stream_options(microphone, rate, step, min(2, microphone.inputs))) as stream:
        chunks = []
        for _ in range(round(seconds * 50)):
            chunk, overflow = stream.read(step)
            if overflow:
                raise RuntimeError("Пропущены блоки микрофона. Повторите запись.")
            chunks.append(mono(chunk))
    return resample(np.concatenate(chunks), rate)


def listen(samples):
    found, _, default = devices()
    speaker = select(found, "", default, "outputs", False)
    if speaker is None:
        raise RuntimeError("Подключите наушники или динамики для прослушивания")
    samples = resample(samples, RATE, speaker.rate)
    with sd.OutputStream(**stream_options(speaker, speaker.rate, 0, min(2, speaker.outputs))) as stream:
        stream.write(np.broadcast_to(samples[:, None], (len(samples), min(2, speaker.outputs))).copy())


class OutputMonitor:
    def __init__(self, engine, available, default, rate, size):
        self.engine = engine
        self.available = available
        self.default = default
        self.rate = rate
        self.size = size
        self.max_age = max(0.08, 3 * size / rate)
        self.blocks = deque(maxlen=3)
        self.cancel = threading.Event()
        self.wake = threading.Event()
        self.connected = None
        self.status = None, ""
        self.thread = threading.Thread(target=self.run, name="output-monitor", daemon=True)

    def relay(self, epoch, samples):
        request = self.connected
        if request is not None and request == self.engine._monitor_request:
            self.blocks.append((request, epoch, time.perf_counter(), samples))

    def play(self, output, frames, _timing, _status):
        output.fill(0)
        request = self.connected
        mode = self.engine._mode
        if (
            self.cancel.is_set() or self.engine.stopping or self.engine._reconnect.is_set()
            or request is None or request != self.engine._monitor_request
            or mode[2] or not (mode[1] or mode[3]) or frames != self.size
        ):
            return
        now = time.perf_counter()
        for _ in range(self.blocks.maxlen):
            try:
                source, epoch, stamp, samples = self.blocks.popleft()
            except IndexError:
                return
            if source == request and epoch == mode[0] and now - stamp < self.max_age:
                if request == self.engine._monitor_request and mode == self.engine._mode:
                    output[:] = samples[:, None]
                return

    def run(self):
        ole = ctypes.windll.ole32
        result = ole.CoInitializeEx(None, 0)
        if result < 0:
            LOG.warning("COM для прослушивания недоступен: 0x%08x", result & 0xFFFFFFFF)
            self.status = None, "Windows не смогла подключить прослушивание"
            return
        try:
            self.run_stream()
        finally:
            ole.CoUninitialize()

    def run_stream(self):
        previous = None
        while not self.cancel.is_set():
            request = self.engine._monitor_request
            if request == previous:
                self.wake.wait(0.1)
                self.wake.clear()
                continue
            previous = request
            if request[1] is None:
                continue
            device = select(self.available, request[1], self.default, "outputs", False)
            if device is None:
                self.status = request, "Выход для прослушивания недоступен"
                continue
            try:
                with sd.OutputStream(callback=self.play, **stream_options(device, self.rate, self.size, min(2, device.outputs))) as stream:
                    self.connected = request
                    self.status = request, f"Прослушивание · {device.name}"
                    while not self.cancel.is_set() and request == self.engine._monitor_request:
                        self.wake.wait(0.1)
                        self.wake.clear()
                        if not stream.active:
                            raise AudioDisconnected("Отключилось устройство воспроизведения")
            except (sd.PortAudioError, RuntimeError) as exc:
                LOG.warning("Прослушивание выхода прервано: %s", exc)
                self.status = request, "Не удалось воспроизвести звук. Проверьте выбранный выход."
            finally:
                self.connected = None
                self.blocks.clear()

    def close(self):
        self.cancel.set()
        self.wake.set()
        self.thread.join(timeout=2)


@dataclass(frozen=True, slots=True)
class Telemetry:
    status: str = "Выключена"
    state: str = "off"
    source_db: float = -90.0
    output_db: float = -90.0
    owner: float = 0.0
    other: float = 0.0
    latency_ms: float | None = None
    xruns: int = 0
    compute: str = ""
    voice: str = ""
    inference_missed: int = 0
    attenuation_db: float | None = None
    cable_exclusive: bool = False


class AudioEngine:
    def __init__(self):
        self.telemetry = Telemetry()
        self._thread = None
        self._stop = threading.Event()
        self._reconnect = threading.Event()
        self._mode = (0, False, False, False)
        self._voice_controls = ("off", 0, 100)
        self.noise_suppression = False
        self.noise_mode = "standard"
        self._monitor_request = (0, None)
        self._monitor = None
        self._wesep_runtimes = OrderedDict()
        self._wesep_lock = threading.Lock()

    @property
    def monitoring(self):
        return self._monitor_request[1] is not None

    @property
    def monitor_status(self):
        if not self.monitoring:
            return ""
        monitor = self._monitor
        if monitor is not None and not monitor.cancel.is_set():
            request, hint = monitor.status
            if request == self._monitor_request or (request is None and hint):
                return hint
        return "Подключение прослушивания…"

    def set_monitor(self, device):
        revision, previous = self._monitor_request
        if device != previous:
            self._monitor_request = revision + 1, device
            monitor = self._monitor
            if monitor is not None:
                monitor.wake.set()

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def stopping(self):
        return self._stop.is_set()

    def set_mode(self, enabled, muted, bypass):
        epoch, old_enabled, old_muted, old_bypass = self._mode
        if (enabled, muted, bypass) != (old_enabled, old_muted, old_bypass):
            self._mode = (epoch + 1, enabled, muted, bypass)

    def set_voice_controls(self, effect, pitch_shift, strength):
        self._voice_controls = effect, pitch_shift, strength

    def prepare_wesep(self, settings):
        key = settings.compute, settings.preset, settings.threads
        vectors = load_profile(precision="wesep", identifier=settings.voice_profile)
        with self._wesep_lock:
            runtimes = self._wesep_runtimes.get(key)
            if runtimes is not None:
                self._wesep_runtimes.move_to_end(key)
        separator = create_separator(settings, vectors, wesep_runtimes=runtimes)
        if runtimes is None:
            with self._wesep_lock:
                self._wesep_runtimes[key] = separator.runtimes
                if len(self._wesep_runtimes) > 2:
                    self._wesep_runtimes.popitem(last=False)
        return separator

    def start(self, settings):
        if self.busy:
            raise RuntimeError("Аудиопоток уже запущен")
        self._stop.clear()
        self._reconnect.clear()
        self.noise_suppression = settings.noise_suppression
        self.noise_mode = settings.noise_mode
        self.telemetry = Telemetry("Подключение аудиоустройств", "loading")
        self._thread = threading.Thread(target=self._run, args=(replace(settings),), name="audio-inference", daemon=True)
        self._thread.start()

    def reconnect(self):
        self._reconnect.set()

    def stop(self, wait=False):
        self._stop.set()
        if wait and self._thread:
            self._thread.join(timeout=8)

    def _run(self, settings):
        separator = None
        pending = None
        refresh = False
        retry = 0.25

        def prepare(future):
            try:
                if settings.model == "wesep":
                    model = self.prepare_wesep(settings)
                else:
                    model = create_separator(settings, load_profile(precision=settings.model, identifier=settings.voice_profile))
                future.set_result(model)
            except Exception as exc:
                future.set_exception(exc)

        def ready_separator():
            nonlocal pending, separator
            if separator is not None:
                return separator
            if pending is None:
                pending = Future()
                threading.Thread(target=prepare, args=(pending,), name="separator-loader", daemon=True).start()
            if pending.done():
                model = pending.result()
                separator = BufferedInference(model, settings.block_ms) if settings.model == "wesep" else model
                pending = None
            return separator

        try:
            while not self._stop.is_set():
                self._reconnect.clear()
                try:
                    if not self._stop.is_set():
                        self._streams(settings, separator, refresh, ready_separator)
                    refresh = self._reconnect.is_set()
                    retry = 0.25
                except (sd.PortAudioError, AudioDisconnected) as exc:
                    if self.telemetry.state in ("on", "bypass"):
                        retry = 0.25
                    LOG.warning("Аудиоустройство недоступно: %s", exc)
                    self.telemetry = Telemetry(f"Восстановление аудиоустройств. {exc}", "error")
                    refresh = True
                    self._stop.wait(retry)
                    retry = min(3, retry * 2)
                except Exception as exc:
                    LOG.exception("Фильтрация остановлена")
                    self.telemetry = Telemetry(str(exc) or type(exc).__name__, "error")
                    return
        finally:
            self._monitor = None
            if isinstance(separator, BufferedInference):
                separator.close()
            if self._stop.is_set():
                self.telemetry = Telemetry()

    def _streams(self, config, separator, refresh, ready_separator=None):
        available, default, default_output = devices(refresh=refresh)
        mic = select(available, config.microphone, default, "inputs", False)
        cable = select(available, config.cable, -1, "outputs", True)
        if mic is None or cable is None:
            raise AudioDisconnected("Проверьте вход и драйвер VB-CABLE")
        reference = None
        rate = config.sample_rate
        size = rate * config.block_ms // 1000
        internal_size = RATE * config.block_ms // 1000
        incoming = deque(maxlen=config.queue_blocks)
        outgoing = deque(maxlen=config.queue_blocks)
        references = deque(maxlen=config.queue_blocks + 10)
        input_ready = threading.Event()
        sequence = 0
        losses = Counter()
        latency = None
        output_started = False
        refilling = False
        last_capture = last_output = last_delivery = time.perf_counter()
        report_time = last_delivery
        reported_losses = Counter()
        delivery_epoch = -1
        max_age = max(0.095, config.block_ms * (config.queue_blocks + 2) / 1000)
        down = StreamResampler(rate, RATE)
        model_delay = separator.delay if separator else 0
        voice_output = VoiceOutput(rate, model_delay, down.delay)
        effect_output = VoiceEffect(rate)
        noise = None
        down_ref = StreamResampler(rate, RATE)
        input_gain = 10.0 ** (config.gain_db / 20)
        aec = None
        last_owner = 0.0
        attenuation = None
        attenuation_at = 0.0
        processed_epoch = -1
        if separator:
            separator.reset()

        def report_losses(tick, *, final=False):
            nonlocal report_time, reported_losses
            elapsed = tick - report_time
            if not final and elapsed < 15:
                return
            snapshot = losses.copy()
            delta = snapshot - reported_losses
            if delta:
                details = ", ".join(f"{cause} {count}" for cause, count in delta.most_common())
                LOG.warning("Пропуски аудиоблоков: +%d за %.1f с, всего за поток %d (%s)",
                            delta.total(), elapsed, snapshot.total(), details)
            report_time, reported_losses = tick, snapshot

        def capture(data, frames, timing, status):
            nonlocal sequence, last_capture
            now = time.perf_counter()
            last_capture = now
            stamp = adc_clock(now, timing, config.block_ms / 1000)
            if frames != size:
                losses["размер входного блока"] += 1
                sequence += 1
                return
            if status.input_overflow:
                losses["переполнение WASAPI на входе"] += 1
                sequence += 1
            elif len(incoming) == incoming.maxlen:
                losses["очередь входа заполнена"] += 1
            incoming.append((sequence, now, stamp, mono(data), self._mode[0]))
            sequence += 1
            input_ready.set()

        def capture_reference(data, frames, timing, status):
            if frames == size and not status.input_overflow:
                stamp = adc_clock(time.perf_counter(), timing, config.block_ms / 1000)
                references.append((stamp, mono(data)))

        def play(out, frames, timing, status):
            nonlocal latency, last_output, last_delivery, output_started, refilling
            now = time.perf_counter()
            last_output = now
            out.fill(0)
            current = self._mode
            if self._stop.is_set() or self._reconnect.is_set() or current[2] or not (current[1] or current[3]):
                return
            if frames != size:
                losses["размер выходного блока"] += 1
                return
            if status.output_underflow:
                losses["нехватка данных WASAPI на выходе"] += 1
            if refilling and len(outgoing) < 2:
                losses["выход пополняет очередь"] += 1
                return
            try:
                packet = outgoing.popleft()
            except IndexError:
                packet = None
            if packet is None:
                if output_started and not status.output_underflow:
                    losses["очередь выхода опустела"] += 1
                refilling = output_started
                return
            refilling = False
            revision, received, stamp, block, effect_delay = packet
            if revision != current[0] or current != self._mode:
                return
            if now - received >= max_age:
                losses["блок устарел на выходе"] += 1
                return
            out[:] = block[:, None]
            last_delivery = now
            monitor.relay(revision, block)
            output_started = True
            dac = timing.outputBufferDacTime - timing.currentTime
            total = (now + max(0, dac) - stamp) * 1000 + effect_delay
            latency = total if latency is None else 0.85 * latency + 0.15 * total

        from contextlib import ExitStack
        with ExitStack() as streams:
            streams.callback(lambda: report_losses(time.perf_counter(), final=True))
            monitor = OutputMonitor(self, available, default_output, rate, size)
            microphone = streams.enter_context(sd.InputStream(callback=capture, **stream_options(mic, rate, size, min(2, mic.inputs))))
            output, exclusive = open_cable_output(streams, cable, rate, size, play, config.cable_exclusive_opt_in)
            reference_stream = None
            self._monitor = monitor
            monitor.thread.start()
            streams.callback(monitor.close)
            previous_sequence = None
            while not (self._stop.is_set() or self._reconnect.is_set()):
                tick = time.perf_counter()
                report_losses(tick)
                if tick - min(last_capture, last_output) > 1.4:
                    endpoint = mic.name if last_capture <= last_output else cable.name
                    raise AudioDisconnected(f"Нет вызовов аудиодрайвера: {endpoint}")
                active_epoch, filtered, muted, bypass = self._mode
                if delivery_epoch != active_epoch:
                    delivery_epoch, last_delivery = active_epoch, tick
                if not muted and (filtered or bypass) and tick - last_delivery > 1.4:
                    raise AudioDisconnected("В VB-CABLE перестали поступать аудиоблоки")
                if not incoming:
                    input_ready.wait(0.065)
                    input_ready.clear()
                    if not all(item.active for item in (microphone, output, reference_stream) if item is not None):
                        raise AudioDisconnected("Поток прерван")
                    continue
                serial, received, stamp, raw, epoch = incoming.popleft()
                mode = self._mode
                current, enabled, muted, bypass = mode
                # The driver clock estimates latency. Queue expiry uses the callback arrival time.
                if current != epoch:
                    continue
                if time.perf_counter() - received >= max_age:
                    losses["блок устарел на входе"] += 1
                    continue
                if enabled and not muted:
                    if separator is None and ready_separator is not None:
                        separator = ready_separator()
                        if separator is not None:
                            model_delay = separator.delay
                            processed_epoch = -1
                    if config.echo and separator is not None and reference_stream is None:
                        reference = select(available, config.reference, -1, "inputs") if config.reference else None
                        if reference is None or reference.index == mic.index:
                            raise RuntimeError("Выберите отдельный опорный вход для эхоподавления")
                        if corresponding_input(cable, available) == reference:
                            raise RuntimeError("Опорный вход должен содержать сигнал динамиков. Выберите отдельный кабель.")
                        reference_stream = streams.enter_context(sd.InputStream(
                            callback=capture_reference, **stream_options(reference, rate, size, min(2, reference.inputs)),
                        ))
                        processed_epoch = -1
                mode_changed = processed_epoch != current
                if mode_changed or (previous_sequence is not None and serial != previous_sequence + 1):
                    if separator:
                        separator.reset()
                    down = StreamResampler(rate, RATE)
                    voice_output = VoiceOutput(rate, model_delay, down.delay)
                    effect_output = VoiceEffect(rate)
                    if reference:
                        aec = EchoCanceller(internal_size)
                        down_ref = StreamResampler(rate, RATE)
                    if mode_changed:
                        noise = None
                        outgoing.clear()
                        latency = None
                        output_started = False
                        refilling = False
                    last_owner = 0.0
                    processed_epoch = current
                    attenuation = None
                previous_sequence = serial
                if self.noise_suppression and noise is None and not muted and (enabled or bypass):
                    noise = create_noise_suppressor(rate)
                elif not self.noise_suppression:
                    noise = None
                owner = other = 0.0
                if muted or not (enabled or bypass):
                    cleaned = np.zeros_like(raw)
                    status, state = ("Микрофон отключён", "muted") if muted else ("Фильтрация выключена · тишина", "off")
                elif not enabled:
                    cleaned = raw
                    status, state = ("Шумоподавление включено" if noise else "Передаётся исходный сигнал"), "bypass"
                elif separator is None:
                    cleaned = np.zeros_like(raw)
                    status, state = "VB-CABLE подключён · загрузка нейросети", "loading"
                else:
                    original = raw * input_gain
                    block = down.push(original)
                    if aec:
                        ref = nearest_reference(references, stamp, config.block_ms / 1000)
                        block = aec.push(block, down_ref.push(ref if ref is not None else np.zeros_like(raw)), last_owner < 0.25)
                    if isinstance(separator, BufferedInference):
                        separator.model.isolate_background = self.noise_suppression and self.noise_mode == "voice"
                    block, owner, other = separator.process(np.clip(block, -1, 1, out=block))
                    last_owner = owner
                    direct = None if aec else getattr(separator, "direct", None)
                    cleaned = voice_output.apply(block, original, direct)
                    reference_db = dbfs(voice_output.aligned_input)
                    if reference_db > -55:
                        drop_db = max(0.0, reference_db - dbfs(cleaned))
                        attenuation = drop_db if attenuation is None else 0.83 * attenuation + 0.17 * drop_db
                        attenuation_at = tick
                    elif tick - attenuation_at > 0.6:
                        attenuation = None
                    status, state = "Фильтрация включена", "on"
                if self._mode == mode and not muted and (enabled or bypass):
                    processing_delay = 0.0
                    if state != "loading":
                        if noise:
                            cleaned = noise.push(cleaned, isolation=self.noise_mode == "voice")
                            processing_delay += 1000 * noise.delay / rate
                        effect, pitch, strength = self._voice_controls
                        if strength == 0:
                            effect = "off"
                        cleaned = effect_output.apply(cleaned, effect, pitch, strength)
                        processing_delay += effect_output.delay_ms
                        if enabled:
                            cleaned = np.clip(cleaned * (config.volume / 100), -1, 1)
                            processing_delay += 1000 * voice_output.delay
                        elif noise or effect != "off" or pitch != 0:
                            cleaned = np.clip(cleaned, -1, 1)
                    if len(outgoing) == outgoing.maxlen:
                        losses["очередь выхода заполнена"] += 1
                    outgoing.append((epoch, received, stamp, cleaned, processing_delay))
                if isinstance(separator, BufferedInference):
                    losses["очередь WeSep заполнена"] = separator.queue_full
                    losses["WeSep не успел к сроку"] = separator.deadline_missed
                    missed = separator.missed
                else:
                    missed = 0
                self.telemetry = Telemetry(
                    status, state, dbfs(raw), dbfs(cleaned), owner, other, latency, losses.total(),
                    separator.provider if enabled and separator else "",
                    inference_missed=missed, attenuation_db=attenuation if state == "on" else None,
                    cable_exclusive=exclusive,
                )


class AudioDisconnected(RuntimeError):
    pass


def adc_clock(now, timing, period):
    diff = timing.currentTime - timing.inputBufferAdcTime
    return now - (diff if 0 <= diff < 1 else period)


def nearest_reference(buffer, stamp, duration):
    while len(buffer) >= 2 and buffer[1][0] <= stamp:
        buffer.popleft()
    candidates = list(buffer.copy())[:2]
    if not candidates:
        return None
    position, block = min(candidates, key=lambda entry: abs(entry[0] - stamp))
    if abs(position - stamp) > duration * 1.3:
        return None
    buffer.popleft()
    if position != candidates[0][0] and buffer:
        buffer.popleft()
    return block


def corresponding_input(cable, available):
    # VB-CABLE exposes the recording side under a user-editable endpoint label.
    exact = [device for device in available if device.inputs and "personal voice microphone" in device.name.casefold()]
    if len(exact) == 1:
        return exact[0]
    if "cable input" in cable.name.casefold():
        outputs = [device for device in available if device.inputs and "cable output" in device.name.casefold()]
        if len(outputs) == 1:
            return outputs[0]
    return None
