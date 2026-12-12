import json
import logging
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, fields
from logging.handlers import RotatingFileHandler
from pathlib import Path

APP_NAME = "Personal Voice Microphone"
APP_USER_MODEL_ID = "PersonalVoiceMicrophone.Desktop"
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PersonalVoiceMicrophone"
LOG = logging.getLogger(__name__)
PROFILE_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class VoiceStyle:
    label: str
    semitones: float
    bass: float
    body: float
    presence: float


VOICE_STYLES = {
    "announcer": VoiceStyle("Диктор", -3.0, 1.50, 1.04, 1.24),
    "villain": VoiceStyle("Злодей", -7.5, 1.54, 1.08, 0.68),
    "cartoon": VoiceStyle("Мультгерой", 8.5, 0.50, 0.91, 1.39),
    "giant": VoiceStyle("Великан", -10.0, 1.75, 1.23, 0.80),
    "imp": VoiceStyle("Бесёнок", 11.0, 0.40, 0.72, 1.30),
}
VOICE_EFFECT_GROUPS = (
    ("", {"off": "Без эффекта", "low": "Ниже", "high": "Выше", "robot": "Робот"}),
    ("Персонажи", {key: style.label for key, style in VOICE_STYLES.items()}),
    ("Звуковые эффекты", {"radio": "Рация", "overdrive": "Перегруз", "chorus": "Двойной голос", "echo": "Эхо"}),
)
VOICE_EFFECTS = {key: label for _, group in VOICE_EFFECT_GROUPS for key, label in group.items()}
HOTKEY_ACTIONS = {"filter": "Переключить фильтрацию", "overlay": "Показать или скрыть панель звука", "next": "Следующий эффект", **VOICE_EFFECTS}
DEFAULT_HOTKEYS = {"filter": "Ctrl+Alt+F8", "overlay": "Alt+T", "next": "Ctrl+Alt+F9", "off": "Ctrl+Alt+F10"}
NOISE_MODES = {"standard": "Мягкий", "voice": "Изоляция голоса"}

PRESETS = {
    "Экономичный": dict(block_ms=30, queue_blocks=4, hold_ms=80, threads=1, threshold=36, suppression=96),
    "Сбалансированный": dict(block_ms=20, queue_blocks=5, hold_ms=50, threads=2, threshold=41, suppression=98),
    "Максимальное качество": dict(block_ms=20, queue_blocks=8, hold_ms=40, threads=4, threshold=42, suppression=98),
    "Игровой": dict(block_ms=10, queue_blocks=4, hold_ms=60, threads=2, threshold=39, suppression=97),
    "Строгий": dict(block_ms=20, queue_blocks=6, hold_ms=30, threads=3, threshold=57, suppression=100),
}


@dataclass(slots=True)
class Settings:
    microphone: str = ""
    cable: str = ""
    monitor_device: str = ""
    reference: str = ""
    theme: str = "Тёмная"
    preset: str = "Сбалансированный"
    compute: str = "Авто"
    model: str = "wesep"
    voice_profile: str = ""
    effect: str = "off"
    effect_hotkeys: bool = True
    hotkeys: dict[str, str] = field(default_factory=DEFAULT_HOTKEYS.copy)
    pitch_shift: int = 0
    effect_strength: int = 100
    sample_rate: int = 48000
    block_ms: int = 20
    queue_blocks: int = 5
    hold_ms: int = 50
    threads: int = 2
    sensitivity: int = 50
    suppression: int = 98
    threshold: int = 41
    gain_db: int = 0
    volume: int = 100
    echo: bool = False
    noise_suppression: bool = False
    noise_mode: str = "standard"
    bypass: bool = True
    cable_exclusive_opt_in: bool = False
    start_tray: bool = False
    auto_filter: bool = False
    remember: bool = False
    last_enabled: bool = False
    last_muted: bool = False

    def use_preset(self, name):
        self.preset = name
        for key, value in PRESETS[name].items():
            setattr(self, key, value)

    def audio_changed(self, previous):
        names = (
            "microphone", "cable", "reference", "preset", "compute", "model", "voice_profile",
            "sample_rate", "block_ms", "queue_blocks", "hold_ms", "threads", "sensitivity",
            "suppression", "threshold", "gain_db", "volume", "echo", "noise_suppression", "bypass", "cable_exclusive_opt_in",
        )
        return any(getattr(self, name) != getattr(previous, name) for name in names)

    @classmethod
    def load(cls):
        path = DATA / "settings.json"
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                raise ValueError("Ожидался JSON-объект")
        except FileNotFoundError:
            return cls()
        except (ValueError, OSError):
            LOG.exception("Не удалось прочитать настройки")
            return cls()
        out = cls()
        for item in fields(out):
            current = getattr(out, item.name)
            value = values.get(item.name, current)
            if type(value) is type(current) and (not isinstance(value, int) or isinstance(value, bool) or abs(value) <= 192000):
                setattr(out, item.name, value)
        for name, valid in {
            "theme": ("Тёмная", "Светлая"), "preset": PRESETS, "compute": ("Авто", "CPU", "GPU"), "effect": VOICE_EFFECTS,
            "model": ("wesep", "int8", "fp32"), "sample_rate": (16000, 32000, 44100, 48000), "block_ms": (10, 20, 30, 40),
            "noise_mode": NOISE_MODES,
        }.items():
            if getattr(out, name) not in valid:
                setattr(out, name, getattr(cls(), name))
        if not PROFILE_ID.fullmatch(out.voice_profile):
            out.voice_profile = ""
        out.hotkeys = {
            key: value for key, value in out.hotkeys.items()
            if key in HOTKEY_ACTIONS and isinstance(value, str) and len(value) <= 40
        }
        if {"filter", "overlay"} - out.hotkeys.keys():
            from .hotkeys import hotkey_bindings, windows_shortcut

            try:
                taken = set(hotkey_bindings(out.hotkeys).values())
            except ValueError:
                taken = None
            for name in ("filter", "overlay"):
                shortcut = DEFAULT_HOTKEYS[name]
                out.hotkeys.setdefault(name, "" if taken is None or windows_shortcut(shortcut) in taken else shortcut)
        for name, limits in {
            "queue_blocks": (2, 12), "hold_ms": (10, 200), "threads": (1, 8), "sensitivity": (0, 100),
            "suppression": (0, 100), "threshold": (0, 100), "gain_db": (-24, 24), "volume": (0, 150),
            "pitch_shift": (-12, 12), "effect_strength": (0, 100),
        }.items():
            setattr(out, name, max(limits[0], min(limits[1], getattr(out, name))))
        return out

    def save(self):
        atomic_json(DATA / "settings.json", asdict(self))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def configure_logging():
    DATA.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(DATA / "application.log", maxBytes=1024 * 1024, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", handlers=[handler])
