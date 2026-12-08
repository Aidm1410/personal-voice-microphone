import hashlib
import json
import logging
import os
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy import fft
from scipy.special import expit, softmax

from .dsp import HOP, RATE, NoiseSuppressor, dbfs
from .settings import DATA, PROFILE_ID, atomic_json
from .wesep import ENCODER_ID, WeSepSeparator, fbank

LOG = logging.getLogger(__name__)
MODEL_DIR = Path(os.environ.get("PERSONAL_VOICE_MODELS", DATA / "models"))
PROFILE = DATA / "voice-profile.json"
REVISION = "b5d2c532a322c4a3a851b9fbe1db4854cf201d3d"
SCICOM = f"https://huggingface.co/Scicom-intl/voice-isolator-cpu/resolve/{REVISION}"
ASSETS = {
    "tse.json": (f"{SCICOM}/agent/config.json", "f96cb89f4a5cc6fae71086774de9bcf9181d1aa60fa8decb2f14dd835cf0a64b"),
    "tse-int8.onnx": (f"{SCICOM}/agent/int8/step.onnx", "c5c820d8ae51474adca5bbee32e0a6a3f567987af5e0d2f7a4a88125e534d02c"),
    "tse-fp32.onnx": (f"{SCICOM}/agent/step.onnx", "1ab285412b797a2420f2cc9214682f2f12100eb4d272eb6c10dd6640f573f38c"),
    "speaker.onnx": (f"{SCICOM}/agent/enroll.onnx", "221dfa6d435d7ec996013a5f3110c6c8e9f59e02bbb7d6831331b36c4ded6029"),
    "vad.onnx": ("https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx", "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"),
    "segmentation.tar.bz2": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2", "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    ),
}
SEGMENTATION_HASH = "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_models(precision="int8", folder=MODEL_DIR, report=lambda message: None):
    folder.mkdir(parents=True, exist_ok=True)

    def download(name):
        url, expected = ASSETS[name]
        path = folder / name
        if path.is_file() and sha256(path) == expected:
            return
        with tempfile.NamedTemporaryFile(dir=folder, prefix=f"{name}-", suffix=".download", delete=False) as file:
            temporary = Path(file.name)
        try:
            report(f"Загрузка {name}…")
            request = Request(url, headers={"User-Agent": "PersonalVoiceMicrophone/1"})
            with urlopen(request, timeout=60) as response, temporary.open("wb") as file:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 150 * 1024 * 1024:
                        raise ValueError(f"Слишком большой файл модели {name}")
                    file.write(chunk)
            if sha256(temporary) != expected:
                raise ValueError(f"Контрольная сумма не совпала для {name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    names = ["vad.onnx"]
    if precision != "wesep":
        names.extend(("tse.json", f"tse-{precision}.onnx", "speaker.onnx"))
    seg_path = folder / "segmentation.onnx"
    if not seg_path.is_file() or sha256(seg_path) != SEGMENTATION_HASH:
        names.append("segmentation.tar.bz2")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, names))
    if "segmentation.tar.bz2" in names:
        archive_path = folder / "segmentation.tar.bz2"
        with tempfile.NamedTemporaryFile(dir=folder, prefix="segmentation-", suffix=".download", delete=False) as file:
            temporary = Path(file.name)
        try:
            with tarfile.open(archive_path, "r:bz2") as archive:
                with archive.extractfile("sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx") as model:
                    temporary.write_bytes(model.read(8 * 1024 * 1024))
            if sha256(temporary) != SEGMENTATION_HASH:
                raise ValueError("Контрольная сумма модели проверки записи не совпала")
            temporary.replace(seg_path)
        finally:
            temporary.unlink(missing_ok=True)
    report("Модели готовы")


def model_ready(precision, folder=MODEL_DIR):
    extraction = ("wesep-separator.onnx", "wesep-speaker.onnx") if precision == "wesep" else ("tse.json", f"tse-{precision}.onnx", "speaker.onnx")
    return all(model_file(folder, name).is_file() for name in (*extraction, "vad.onnx", "segmentation.onnx"))


def model_file(folder, name):
    path = folder / name
    if not path.exists() and folder == MODEL_DIR:
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS) / "models" / name
        local_build = Path(__file__).resolve().parents[1] / "build" / "models" / name
        if local_build.is_file():
            return local_build
    return path


def session(path, threads=1, gpu=False):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if gpu:
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("GPU недоступен. Требуется ONNX Runtime DirectML и совместимый адаптер DirectX 12.")
        options.enable_mem_pattern = False
        providers.insert(0, "DmlExecutionProvider")
    result = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if gpu and "DmlExecutionProvider" not in result.get_providers():
        raise RuntimeError("Не удалось запустить DirectML")
    return result


def unit(vector):
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Не удалось вычислить голосовой отпечаток")
    return vector / norm


def validate_vectors(data, precision="int8"):
    vectors = np.asarray(data, dtype=np.float32)
    dimension = 192 if precision == "wesep" else 256
    if vectors.ndim != 2 or vectors.shape[1] != dimension or not (1 <= len(vectors) <= 16):
        raise ValueError("Неверный размер голосового профиля")
    for vector in vectors:
        unit(vector)
    return vectors


def profile_path(precision, identifier=""):
    if identifier:
        if not PROFILE_ID.fullmatch(identifier):
            raise ValueError("Неверный идентификатор голосового профиля")
        return PROFILE.parent / "profiles" / f"{identifier}.json"
    return PROFILE.with_name("voice-profile-wesep.json") if precision == "wesep" else PROFILE


def read_profile(path, precision):
    encoder = ENCODER_ID if precision == "wesep" else REVISION
    if path.stat().st_size > 200_000:
        raise ValueError("Неверный размер файла")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("encoder") != encoder:
        raise ValueError("Голосовой профиль создан другой моделью")
    return saved


def load_profile(path=None, precision="int8", *, identifier=""):
    path = path or profile_path(precision, identifier)
    try:
        saved = read_profile(path, precision)
        return validate_vectors(saved.get("samples"), precision)
    except FileNotFoundError as exc:
        raise ValueError("Сначала зарегистрируйте голос") from exc
    except (TypeError, ValueError, OSError) as exc:
        raise ValueError(f"Не удалось прочитать голосовой профиль. Зарегистрируйте голос заново. {exc}") from exc


def save_profile(vectors, path=None, precision="int8", *, identifier="", name=None):
    vectors = validate_vectors(vectors, precision)
    encoder = ENCODER_ID if precision == "wesep" else REVISION
    path = path or profile_path(precision, identifier)
    data = {"encoder": encoder, "samples": vectors.tolist()}
    if identifier:
        name = name if name is not None else read_profile(path, precision).get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40 or not name.isprintable():
            raise ValueError("Имя профиля должно содержать от 1 до 40 печатных символов")
        data["name"] = name.strip()
    atomic_json(path, data)


def available_profiles(precision):
    profiles = {}
    try:
        load_profile(precision=precision)
    except ValueError:
        pass
    else:
        profiles[""] = "Основной"
    named = []
    for path in (PROFILE.parent / "profiles").glob("*.json"):
        if not PROFILE_ID.fullmatch(path.stem):
            continue
        try:
            saved = read_profile(path, precision)
            validate_vectors(saved.get("samples"), precision)
        except (OSError, TypeError, ValueError):
            continue
        name = saved.get("name")
        if isinstance(name, str) and 1 <= len(name.strip()) <= 40 and name.isprintable():
            named.append((path.stem, name.strip()))
    profiles.update(sorted(named, key=lambda profile: profile[1].casefold()))
    return profiles


def periodic_hann(n):
    return (0.5 - 0.5 * np.cos(np.arange(n) * (2 * np.pi / n))).astype(np.float32)


class VAD:
    def __init__(self, runtime):
        self.runtime = runtime
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(64, np.float32)
        self.pending = np.empty(0, np.float32)
        self.probability = 0.0
        self.rate = np.array(RATE, np.int64)

    def push(self, samples, *, preview=False):
        data = np.concatenate((self.pending, samples))
        whole = len(data) // 512 * 512
        state, context = self.state, self.context
        output = []
        for i in range(0, whole, 512):
            chunk = data[i:i + 512]
            p, state = self.runtime.run(None, {"input": np.r_[context, chunk][None], "state": state, "sr": self.rate})
            context = chunk[-64:]
            output.append(float(p.item()))
        if not preview:
            self.state, self.context = state, context
            self.pending = data[whole:]
            if output:
                self.probability = output[-1]
        return output


@cache
def noise_vad_runtime(path):
    return session(path)


def create_noise_suppressor(rate):
    path = model_file(MODEL_DIR, "vad.onnx")
    if not path.is_file():
        LOG.warning("Silero VAD недоступен. Шумоподавление работает только для постоянного фона")
        return NoiseSuppressor(rate)
    return NoiseSuppressor(rate, VAD(noise_vad_runtime(path)))


class Enrollment:
    def __init__(self, folder=MODEL_DIR, precision="int8"):
        self.precision = precision
        speaker = "wesep-speaker.onnx" if precision == "wesep" else "speaker.onnx"
        self.encoder = session(model_file(folder, speaker), 2)
        self.segmentation = session(model_file(folder, "segmentation.onnx"), 2)
        self.vad = session(model_file(folder, "vad.onnx"))
        self.window = np.sqrt(periodic_hann(2 * HOP))

    def embed(self, speech):
        if self.precision == "wesep":
            vector = self.encoder.run(None, {"features": fbank(speech)})[0].reshape(-1)
            unit(vector)
            return vector
        padded = np.pad(speech, (HOP, HOP + (-len(speech)) % HOP)).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(padded, 2 * HOP)[::HOP]
        spectrum = fft.rfft(frames * self.window, axis=-1)
        logpow = np.log(spectrum.real ** 2 + spectrum.imag ** 2 + 1e-8)
        mask = np.arange(len(frames)) < max(1, len(speech) // HOP)
        inputs = {"logpow": logpow[None], "mask": mask[None].astype(np.float32)}
        vector = self.encoder.run(None, inputs)[0].reshape(-1)
        unit(vector)
        return vector

    def analyze(self, speech, previous):
        if not 4 * RATE <= len(speech) <= 10 * RATE or not np.all(np.isfinite(speech)):
            raise ValueError("Нужна запись длительностью 4–10 секунд")
        if np.mean(np.abs(speech) > 0.985) > 0.003:
            raise ValueError("Слышна перегрузка. Уменьшите усиление микрофона.")
        vad = np.asarray(VAD(self.vad).push(speech))
        active = np.flatnonzero(vad >= 0.5)
        if len(active) < 85:
            raise ValueError("Слишком мало разборчивой речи. Прочитайте фразу целиком.")
        windows = speech[: len(vad) * 512].reshape(-1, 512)
        levels = np.sqrt(np.mean(windows ** 2, axis=1))
        if np.median(levels[active]) < 0.008:
            raise ValueError("Голос записан слишком тихо. Подойдите ближе к микрофону.")
        quiet = levels[vad < 0.2]
        if len(quiet) >= 6 and np.median(quiet) * 2.2 > np.median(levels[active]):
            raise ValueError("Фоновый шум слишком громкий. Найдите более тихое место.")
        self.check_overlap(speech)
        start = max(0, int(active[0]) - 4) * 512
        end = min(len(speech), (int(active[-1]) + 5) * 512)
        excerpt = speech[start:end]
        embedding = self.embed(excerpt)
        clean = unit(embedding)
        if previous and sum(float(unit(item) @ clean) for item in previous) / len(previous) < 0.48:
            raise ValueError("Голос отличается от предыдущих образцов. Запишите фразу без посторонних.")
        voiced = windows[active].reshape(-1)
        half = len(voiced) // 2
        if unit(self.embed(voiced[:half])) @ unit(self.embed(voiced[half:])) < 0.35:
            raise ValueError("В разных частях записи слышны разные голоса или сильно меняется звук.")
        return embedding

    def check_overlap(self, speech):
        spec = self.segmentation.get_inputs()[0]
        size = spec.shape[-1] if isinstance(spec.shape[-1], int) else 160000
        waveform = np.pad(speech[:size], (0, max(0, size - len(speech))))
        batch = waveform.reshape((1,) * (len(spec.shape) - 1) + (size,))
        logits = self.segmentation.run(None, {spec.name: batch})[0][0]
        frames = round(len(logits) * min(len(speech), size) / size)
        probabilities = softmax(logits[:frames], axis=-1)
        classes = probabilities.argmax(axis=-1)
        overlap = probabilities[:, 4:].sum(axis=-1)
        if np.count_nonzero(overlap >= 0.45) >= max(10, round(frames * 0.08)):
            raise ValueError("Обнаружена одновременная речь. Повторите запись в тишине.")
        # The first three non-empty classes are the model's local speaker tracks.
        if sum(np.count_nonzero(classes == speaker) >= 20 for speaker in (1, 2, 3)) > 1:
            raise ValueError("Обнаружено несколько говорящих. Повторите запись самостоятельно.")


class Separator:
    """Scicom streaming graph, with a fixed user profile and no live enrolment."""

    def __init__(self, settings, vectors, folder=MODEL_DIR):
        import time
        import onnxruntime as ort

        if not model_ready(settings.model, folder):
            raise FileNotFoundError("Загрузите нейросети в приложении или через download-models.ps1")
        self.delay = HOP
        self.config = json.loads(model_file(folder, "tse.json").read_text(encoding="utf-8"))
        if self.config["hop"] != HOP or self.config["win"] != 2 * HOP or not self.config["gate_out"]:
            raise ValueError("Несовместимый формат потоковой модели")
        vectors = validate_vectors(vectors)
        lengths = np.linalg.norm(vectors, axis=1)
        self.embedding = (unit((vectors / lengths[:, None]).mean(axis=0)) * np.median(lengths))[None]
        self.window = np.sqrt(periodic_hann(2 * HOP))
        frame_width = self.config["head_dim"]
        self.frequencies = self.config["rope_base"] ** (-np.arange(0, frame_width, 2) / frame_width)
        self.vad_runtime = session(model_file(folder, "vad.onnx"))
        model_path = model_file(folder, f"tse-{settings.model}.onnx")
        dml_available = "DmlExecutionProvider" in ort.get_available_providers()
        self.settings = settings
        self.reset()
        if settings.compute == "GPU":
            candidates = (True,)
        elif settings.compute == "Авто" and settings.model == "fp32" and dml_available:
            candidates = (False, True)
        else:
            candidates = (False,)
        tested = []
        for gpu in candidates:
            try:
                self.runtime = session(model_path, settings.threads, gpu=gpu)
                warmup = np.zeros(settings.block_ms * RATE // 1000, dtype=np.float32)
                self.process(warmup)
                tick = time.perf_counter()
                for _ in range(4):
                    self.process(warmup)
                tested.append((time.perf_counter() - tick, gpu, self.runtime))
            except (RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail) as exc:
                if len(candidates) == 1 or not gpu:
                    raise
                LOG.info("DirectML недоступен для модели, используется CPU: %s", exc)
        _, accelerated, self.runtime = min(tested, key=lambda result: result[0])
        self.provider = "DirectML" if accelerated else "CPU"
        self.reset()

    def reset(self):
        self.previous_input = np.zeros(HOP, np.float32)
        self.previous_output = np.zeros(HOP, np.float32)
        self.previous_gain = 0.0
        self.position = 0
        self.history_size = self.config["window"] - 1
        shape = (1, self.config["heads"], self.history_size, self.config["head_dim"])
        self.keys = [np.zeros(shape, np.float32) for _ in range(self.config["layers"])]
        self.values = [np.zeros(shape, np.float32) for _ in self.keys]
        self.order = np.full(self.history_size, -1, np.int64)
        self.states = {state["name"]: np.zeros(state["shape"], np.float32) for state in self.config["states"]}
        self.residual_vad = VAD(self.vad_runtime)
        self.foreign = 0.0
        self.hold = 0

    def process(self, block):
        if not len(block) or len(block) % HOP:
            raise ValueError("Размер блока должен быть кратен 10 мс")
        line = np.concatenate((self.previous_input, block))
        self.previous_input[:] = block[-HOP:]
        frames = np.lib.stride_tricks.sliding_window_view(line, 2 * HOP)[::HOP]
        mixture = fft.rfft(frames * self.window, axis=-1)
        count = len(mixture)
        indices = np.arange(count)
        positions = self.position + indices
        angle = (positions[:, None] * self.frequencies) % (2 * np.pi)
        old = (self.order >= 0) & (self.order > positions[:, None] - self.config["window"])
        mask = np.concatenate((old, indices[None] <= indices[:, None]), axis=1)
        feed = {
            "re": np.ascontiguousarray(mixture.real[None]), "im": np.ascontiguousarray(mixture.imag[None]),
            "emb": self.embedding, "cos": np.cos(angle).astype(np.float32), "sin": np.sin(angle).astype(np.float32),
            "bias": np.where(mask, 0.0, -1e9).astype(np.float32)[None, None], **self.states,
        }
        for i, (keys, values) in enumerate(zip(self.keys, self.values)):
            feed[f"k{i}"] = keys
            feed[f"v{i}"] = values
        outputs = self.runtime.run(None, feed)
        real, imaginary, keys, values = outputs[:4]
        slots = positions % self.history_size
        for i in range(len(self.keys)):
            self.keys[i][:, :, slots] = keys[i]
            self.values[i][:, :, slots] = values[i]
        self.order[slots] = positions
        self.position += count
        self.states = dict(zip(self.states, outputs[4:-1], strict=True))
        probability = expit(outputs[-1].reshape(-1))
        extracted = real[0] + 1j * imaginary[0]
        if not np.all(np.isfinite(extracted)) or not np.all(np.isfinite(probability)):
            raise RuntimeError("Нейросеть вернула некорректный сигнал")
        result = self.synthesize(extracted, probability)
        original = line[:len(block)]
        residual = original - result
        if self.residual_vad.push(residual):
            self.foreign = self.residual_vad.probability if dbfs(residual) > -52 else 0.0
        return result, float(np.max(probability)), self.foreign

    def synthesize(self, extracted, probability):
        settings = self.settings
        threshold = np.clip((20 + 0.70 * settings.threshold + 0.24 * (50 - settings.sensitivity)) / 100, 0.12, 0.94)
        attenuation = settings.suppression / 100
        accumulator = np.zeros((len(extracted) + 1) * HOP, np.float32)
        accumulator[:HOP] = self.previous_output
        gains = []
        for index, (spectrum, p) in enumerate(zip(extracted, probability)):
            signal = fft.irfft(spectrum, n=2 * HOP) * self.window
            start = index * HOP
            accumulator[start:start + 2 * HOP] += signal
            if p >= threshold:
                self.hold = self.settings.hold_ms // 10
            elif p >= threshold * 0.49 and self.hold:
                self.hold -= 1
            else:
                self.hold = 0
            confidence = 1.0 if self.hold else float(np.clip(p / threshold, 0, 1)) ** 5
            gains.append(1 - attenuation * (1 - confidence))
        self.previous_output[:] = accumulator[-HOP:]
        weights = self.window[:HOP] ** 2
        old_gains = np.asarray([self.previous_gain, *gains[:-1]], dtype=np.float32)
        envelope = np.asarray(gains, dtype=np.float32)[:, None] * weights + old_gains[:, None] * (1 - weights)
        self.previous_gain = gains[-1]
        output = accumulator[:-HOP] * envelope.ravel()
        if dbfs(output) < -76 and self.previous_gain < 0.15:
            output.fill(0)
        return output


def create_separator(settings, vectors, folder=MODEL_DIR, *, wesep_runtimes=None):
    if not model_ready(settings.model, folder):
        raise FileNotFoundError("Файлы выбранной нейросети отсутствуют")
    if settings.model == "wesep":
        return WeSepSeparator(settings, vectors, folder, wesep_runtimes)
    return Separator(settings, vectors, folder)
