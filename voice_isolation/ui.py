import logging
import time
from collections import deque
from dataclasses import replace
from itertools import pairwise

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QKeySequenceEdit, QLabel, QLayout, QMessageBox, QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .audio import listen, record
from .diagnostics import cable_delay, evaluate, read_audio
from .icons import OverlayIcon
from .models import Enrollment, load_profile, save_profile
from .platform_windows import DRIVER_URL, autostart_enabled, set_autostart, sound_settings
from .settings import DEFAULT_HOTKEYS, HOTKEY_ACTIONS, NOISE_MODES, PRESETS

LOG = logging.getLogger(__name__)

THEMES = {
    "Тёмная": ("#0c1421", "#142132", "#1d2e43", "#304560", "#eef5ff", "#a5b8ce", "#76e8cb", "#0e2924"),
    "Светлая": ("#eaf2f7", "#ffffff", "#eff5fa", "#c9d9e6", "#10233c", "#49617a", "#096653", "#ffffff"),
}


def apply_theme(app, name):
    bg, panel, field, border, fg, muted, accent, on_accent = THEMES[name]
    hero, blue, amber, red, violet = (
        ("#183b3c", "#78b8ff", "#f0be73", "#ff8292", "#baadff") if name == "Тёмная" else
        ("#def2ed", "#2669ad", "#986000", "#b52e4b", "#6944ac")
    )
    app.setStyle("Fusion")
    app.setStyleSheet(f"""
        QWidget {{ background: {bg}; color: {fg}; font: 10.5pt 'Segoe UI'; }}
        QWidget#soundOverlay {{ background: transparent; }}
        QFrame[panel="true"] {{ background: {panel}; border: 1px solid {border}; border-radius: 14px; }}
        QFrame[surface="hero"] {{ background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
            stop: 0 {hero}, stop: 1 {panel}); }}
        QFrame[panel="true"] QLabel {{ background: transparent; }}
        QFrame[panel="true"][surface="overlay"] {{ border-radius: 8px; }}
        QFrame[surface="overlay"] QLabel {{ font-size: 9pt; }}
        QWidget[overlayIcon="true"] {{ color: {accent}; background: transparent; }}
        QFrame[signal] {{ border: 0; border-radius: 5px; background: {muted}; }}
        QFrame[signal="on"], QFrame[signal="bypass"] {{ background: {accent}; }}
        QFrame[signal="effect"] {{ background: {violet}; }}
        QFrame[signal="loading"], QFrame[signal="muted"] {{ background: {amber}; }}
        QFrame[signal="error"] {{ background: {red}; }}
        QLabel[role="title"] {{ font-size: 24pt; font-weight: 700; }}
        QLabel[role="section"] {{ font-size: 13pt; font-weight: 650; }}
        QLabel[role="muted"] {{ color: {muted}; }}
        QLabel[role="stat"] {{ font-size: 16pt; font-weight: 650; }}
        QPushButton, QComboBox, QSpinBox, QKeySequenceEdit {{ min-height: 28px; border: 1px solid {border};
            border-radius: 8px; padding: 3px 10px; background: {field}; }}
        QPushButton:hover, QComboBox:hover, QPushButton:focus, QComboBox:focus {{ border-color: {accent}; }}
        QPushButton:pressed {{ background: {panel}; }}
        QPushButton:checked:enabled {{ color: {on_accent}; background: {accent}; border-color: {accent}; }}
        QPushButton:disabled {{ color: {muted}; background: {panel}; }}
        QPushButton[primary="true"] {{ color: {on_accent}; background: {accent}; font-weight: 650; padding: 5px 16px; }}
        QPushButton[primary="true"]:focus, QPushButton[primary="true"]:hover {{ border-color: {on_accent}; }}
        QPushButton[primary="true"]:disabled {{ background: {field}; color: {muted}; }}
        QPushButton[accentOutline="true"]:enabled {{ color: {accent}; font-weight: 600; }}
        QSlider {{ background: transparent; }}
        QSlider::groove:horizontal {{ height: 5px; border-radius: 2px; background: {field}; }}
        QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
        QSlider::handle:horizontal {{ width: 14px; border: 1px solid {accent}; border-radius: 8px;
            margin: -5px 0; background: {accent}; }}
        QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {panel}; }}
        QFrame[panel="true"] QProgressBar {{ border: 0; border-radius: 4px; background: {field}; }}
        QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}
        QProgressBar[channel="input"]::chunk {{ background: {blue}; }}
        QProgressBar[channel="owner"]::chunk {{ background: {violet}; }}
        QProgressBar[channel="other"]::chunk {{ background: {amber}; }}
        QScrollArea {{ border: none; }}
        QScrollBar:vertical {{ background: {bg}; width: 9px; }}
        QScrollBar::handle:vertical {{ background: {border}; border-radius: 4px; min-height: 26px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
        QMenu {{ background: {panel}; border: 1px solid {border}; padding: 5px; }}
        QMenu::item {{ padding: 7px 26px 7px 28px; }}
        QMenu::item:selected {{ background: {field}; }}
        QMenu::item:disabled {{ color: {muted}; }}
        QMenu::separator {{ background: {border}; height: 1px; margin: 4px 8px; }}
        QTabWidget::pane {{ border: 1px solid {border}; border-radius: 8px; }}
        QTabBar::tab {{ color: {muted}; background: {panel}; border-bottom: 2px solid transparent; padding: 9px 16px; }}
        QTabBar::tab:selected {{ color: {fg}; border-bottom-color: {accent}; }}
        QPlainTextEdit, QAbstractItemView {{ background: {panel}; color: {fg}; selection-background-color: {field}; }}
    """)


def label(text, role="", wrap=False):
    widget = QLabel(text)
    if role:
        widget.setProperty("role", role)
    widget.setWordWrap(wrap)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def card():
    frame = QFrame()
    frame.setProperty("panel", True)
    box = QVBoxLayout(frame)
    box.setContentsMargins(16, 12, 16, 12)
    box.setSpacing(8)
    return frame, box


def combo(entries, value):
    widget = QComboBox()
    widget.addItems(list(entries))
    widget.setCurrentText(value)
    return widget


class SoundHistory:
    window = 5

    def __init__(self):
        self.samples = deque()

    def add(self, tick, state):
        self.samples.append((tick, state))
        cutoff = tick - self.window
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()

    def averages(self):
        if not self.samples:
            return None, None, None, None
        cutoff = self.samples[-1][0] - self.window
        intervals = [(end - max(start, cutoff), end - start, previous, current)
                     for (start, previous), (end, current) in pairwise(self.samples) if end > start]

        def weighted(values):
            duration = sum(weight for weight, value in values if value is not None)
            return sum(weight * value for weight, value in values if value is not None) / duration if duration else None

        duration = sum(span for span, _, _, _ in intervals)
        losses = sum(span / elapsed * (current.xruns - previous.xruns if current.xruns >= previous.xruns else current.xruns)
                     for span, elapsed, previous, current in intervals)
        return (
            losses / duration if duration else None,
            weighted([(span, previous.attenuation_db) for span, _, previous, _ in intervals]),
            weighted([(span, previous.latency_ms) for span, _, previous, _ in intervals]),
            weighted([(span, previous.owner if previous.state == "on" else None) for span, _, previous, _ in intervals]),
        )


class SoundOverlay(QWidget):
    def __init__(self):
        flags = (
            Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.WindowTransparentForInput
        )
        super().__init__(None, flags)
        self.setObjectName("soundOverlay")
        self.setWindowTitle("Состояние микрофона")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        panel = QFrame()
        panel.setProperty("panel", True)
        panel.setProperty("surface", "overlay")
        content = QHBoxLayout(panel)
        content.setContentsMargins(8, 5, 8, 5)
        content.setSpacing(10)
        layout.addWidget(panel)
        self.history = SoundHistory()
        self.values = []
        for symbol in ("losses", "attenuation", "delay", "profile"):
            group = QHBoxLayout()
            group.setSpacing(4)
            value = label("—")
            group.addWidget(OverlayIcon(symbol))
            group.addWidget(value)
            content.addLayout(group)
            self.values.append(value)

    def update_stats(self, state):
        self.history.add(time.monotonic(), state)
        if not self.isVisible():
            return
        for value, amount, (title, pattern) in zip(self.values, self.history.averages(), (
            ("Пропуски блоков", "{:.1f}/с"),
            ("Ослабление сигнала", "{:.1f} дБ"),
            ("Задержка до кабеля", "{:.0f} мс"),
            ("Совпадение с голосовым профилем", "{:.0%}"),
        )):
            text = pattern.format(amount) if amount is not None else "—"
            value.setText(text)
            value.setAccessibleName(f"{title}, среднее за {self.history.window} с: {text}")
        self.adjustSize()
        self.move_to_primary_screen()

    def move_to_primary_screen(self):
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            self.move(area.right() - self.width() - 11, area.top() + 12)

    def show_on_primary_screen(self):
        self.adjustSize()
        self.move_to_primary_screen()
        self.show()


class JobSignals(QObject):
    done = Signal(object)
    error = Signal(str)
    progress = Signal(str)


class Job(QRunnable):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.signals = JobSignals()

    def run(self):
        try:
            self.signals.done.emit(self.method(self.signals.progress.emit))
        except Exception as exc:
            LOG.exception("Фоновая операция завершилась ошибкой")
            self.signals.error.emit(str(exc) or type(exc).__name__)


class WorkDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.task = None
        self.status = label("", "muted", True)

    def launch(self, method, ready, message):
        if self.task is not None:
            return
        self.status.setText(message)
        self.task = Job(method)
        self.task.signals.progress.connect(self.status.setText)
        self.task.signals.done.connect(lambda result: self.finished_task(ready, result))
        self.task.signals.error.connect(self.failed_task)
        self.update_controls()
        QThreadPool.globalInstance().start(self.task)

    def finished_task(self, ready, result):
        self.task = None
        try:
            ready(result)
        except (OSError, ValueError) as exc:
            LOG.exception("Не удалось завершить операцию")
            self.status.setText(str(exc))
        self.update_controls()

    def failed_task(self, error):
        self.task = None
        self.status.setText(error)
        self.update_controls()

    def reject(self):
        if self.task is None:
            super().reject()


class EnrollmentDialog(WorkDialog):
    PHRASES = (
        "Спокойно. Каждое утро я открываю окно, наливаю чай и проверяю, что запланировано на сегодня. После работы я собираюсь пройтись по парку.",
        "Тише обычного. На верхней полке осталась жёлтая коробка, а рядом с ней лежит синяя тетрадь. Завтра я возьму её с собой и запишу несколько мыслей.",
        "Чуть громче и выразительнее. Представьте, как ярко загорелись огни, когда поезд свернул за поворот. Как быстро всё изменилось за несколько минут!",
    )

    def __init__(self, settings, extend=False, parent=None, *, name=None):
        super().__init__(parent)
        self.config = replace(settings)
        self.original = list(load_profile(precision=settings.model, identifier=settings.voice_profile)) if extend else []
        self.name = name
        self.samples = []
        self.analyzer = None
        self.setWindowTitle("Регистрация голоса")
        self.setMinimumWidth(540)
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        title = label(name or "Голосовой профиль", "section", True)
        title.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(title)
        layout.addWidget(label("Три записи по 8 секунд. Говорите в одиночку, без музыки, и начинайте сразу после нажатия. Исходный звук хранится в памяти только до окончания проверки.", "muted", True))
        self.prompt = label("", "section", True)
        layout.addWidget(self.prompt)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.capture = QPushButton("Записать образец")
        self.capture.setProperty("primary", True)
        self.capture.clicked.connect(self.capture_sample)
        self.save_button = QPushButton("Сохранить профиль")
        self.save_button.clicked.connect(self.save)
        cancel = QPushButton("Отмена")
        cancel.clicked.connect(self.reject)
        row.addWidget(self.capture)
        row.addWidget(self.save_button)
        row.addStretch(1)
        row.addWidget(cancel)
        layout.addLayout(row)
        self.update_controls()

    def update_controls(self):
        index = len(self.samples)
        self.capture.setEnabled(self.task is None and index < len(self.PHRASES))
        self.save_button.setEnabled(self.task is None and index == len(self.PHRASES))
        self.prompt.setText(f"{index + 1} / {len(self.PHRASES)}\n{self.PHRASES[index]}" if index < len(self.PHRASES) else "Все образцы прошли проверку")

    def capture_sample(self):
        def work(progress):
            speech = record(self.config.microphone, rate=self.config.sample_rate)
            progress("Проверка качества и голосов…")
            if self.analyzer is None:
                self.analyzer = Enrollment(precision=self.config.model)
            return self.analyzer.analyze(speech, self.original + self.samples)

        def ready(embedding):
            self.samples.append(embedding)
            self.status.setText("Образец принят")

        self.launch(work, ready, "Идёт запись. Прочитайте текст вслух…")

    def save(self):
        try:
            save_profile(
                (self.original + self.samples)[-16:], precision=self.config.model,
                identifier=self.config.voice_profile, name=self.name,
            )
        except (OSError, ValueError) as exc:
            LOG.exception("Не удалось сохранить голосовой профиль")
            self.status.setText(str(exc))
            return
        self.accept()


class TestDialog(WorkDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.config = replace(settings)
        self.result = None
        self.cable_ms = None
        self.setWindowTitle("Проверка микрофона и фильтра")
        self.setMinimumWidth(570)
        layout = QVBoxLayout(self)
        layout.addWidget(label("Сравнение сигнала", "section"))
        layout.addWidget(label("Запишите короткий тест или откройте локальный аудиофайл. Прослушивайте дорожки через наушники. Для SI-SDR и STOI выберите выровненный эталон голоса.", "muted", True))
        self.record_button = self.add_button(layout, "Записать 8 секунд с микрофона", self.capture)
        self.file_button = self.add_button(layout, "Открыть аудиофайл и обработать", self.open_file)
        row = QHBoxLayout()
        self.input_button = self.add_button(row, "Исходный звук", lambda: self.play(self.result.original))
        self.output_button = self.add_button(row, "Обработанный звук", lambda: self.play(self.result.filtered))
        layout.addLayout(row)
        self.cable_button = self.add_button(layout, "Измерить задержку VB-CABLE", self.measure_cable)
        self.report = label("", "", True)
        layout.addWidget(self.report)
        layout.addWidget(self.status)
        layout.addStretch()
        self.add_button(layout, "Закрыть", self.reject)
        self.update_controls()

    @staticmethod
    def add_button(layout, text, action):
        button = QPushButton(text)
        button.clicked.connect(action)
        layout.addWidget(button)
        return button

    def update_controls(self):
        idle = self.task is None
        for button in (self.record_button, self.file_button, self.cable_button):
            button.setEnabled(idle)
        for button in (self.input_button, self.output_button):
            button.setEnabled(idle and self.result is not None)

    def capture(self):
        def work(progress):
            profile = load_profile(precision=self.config.model, identifier=self.config.voice_profile)
            audio = record(self.config.microphone, rate=self.config.sample_rate)
            progress("Нейросеть обрабатывает образец…")
            return evaluate(self.config, profile, audio)

        self.launch(work, self.got_result, "Идёт запись теста…")

    def open_file(self):
        form = "Аудио (*.wav *.flac *.ogg *.mp3);;Все файлы (*)"
        original, _ = QFileDialog.getOpenFileName(self, "Откройте запись или смесь", "", form)
        if not original:
            return
        owner, _ = QFileDialog.getOpenFileName(self, "Эталон владельца (отмена для сравнения на слух)", "", form)

        def work(_):
            profile = load_profile(precision=self.config.model, identifier=self.config.voice_profile)
            return evaluate(self.config, profile, read_audio(original), read_audio(owner) if owner else None)

        self.launch(work, self.got_result, "Обрабатывается локальный файл…")

    def got_result(self, result):
        self.result = result
        self.report.setText("\n".join(f"{key}   {value}" for key, value in result.report.items()))
        self.status.setText("Сравнение готово. Запись остаётся в памяти до закрытия окна.")

    def play(self, samples):
        self.launch(lambda _: listen(samples), lambda _: self.status.setText("Прослушивание завершено"), "Воспроизведение…")

    def measure_cable(self):
        answer = QMessageBox.question(self, "Контрольный сигнал", "Виртуальный микрофон кратко передаст контрольный звук. Прежде чем продолжить, отключите микрофон в Discord, OBS и других приложениях.")
        if answer == QMessageBox.StandardButton.Yes:
            self.launch(lambda _: cable_delay(self.config), self.show_cable_delay, "Измерение задержки кабеля…")

    def show_cable_delay(self, milliseconds):
        self.cable_ms = milliseconds
        self.status.setText(f"Измерена задержка виртуального кабеля: {milliseconds:.1f} мс")


class SettingsDialog(QDialog):
    def __init__(self, settings, references, parent=None):
        super().__init__(parent)
        self.config = replace(settings)
        self.widgets = {}
        self.hotkey_widgets = {}
        self.startup = QCheckBox("Запускать вместе с Windows")
        self.startup.setChecked(autostart_enabled())
        self.setWindowTitle("Настройки")
        self.resize(690, 680)
        outer = QVBoxLayout(self)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)

        self.form = self.add_tab("Основные")
        self.add_combo("theme", "Тема", THEMES)
        self.form.addRow(self.startup)
        self.add_check("start_tray", "При автозапуске открывать в трее")
        self.add_check("auto_filter", "Включать фильтрацию при запуске")
        self.add_check("remember", "Запоминать последнее состояние")

        self.form = self.add_tab("Фильтрация")
        presets = self.add_combo("preset", "Режим работы", PRESETS)
        selector = self.add_combo("model", "Нейросеть", ("wesep", "int8", "fp32"))
        for i, title in enumerate(("WeSep BSRNN", "Scicom INT8", "Scicom FP32")):
            selector.setItemText(i, title)
            selector.setItemData(i, ("wesep", "int8", "fp32")[i])
        selector.setCurrentIndex(selector.findData(self.config.model))
        self.add_combo("compute", "Вычисления", ("Авто", "CPU", "GPU"))
        self.add_combo("block_ms", "Размер аудиоблока, мс", (10, 20, 30, 40))
        self.add_spin("queue_blocks", "Максимум блоков в очереди", 2, 12)
        self.add_spin("threads", "Потоки вычислений", 1, 8)
        self.add_spin("sensitivity", "Чувствительность", 0, 100)
        self.add_spin("threshold", "Порог уверенности владельца", 0, 100)
        self.add_spin("hold_ms", "Удержание подтверждённой речи, мс", 10, 200, 10)
        self.add_spin("suppression", "Подавление сомнительной речи, %", 0, 100)
        presets.currentTextChanged.connect(self.change_preset)

        self.form = self.add_tab("Звук")
        self.add_combo("sample_rate", "Частота ввода и вывода, Гц", (16000, 32000, 44100, 48000))
        self.add_spin("gain_db", "Усиление микрофона, дБ", -24, 24)
        self.add_spin("volume", "Громкость выхода, %", 0, 150)
        self.add_check("echo", "Эхоподавление с опорным входом")
        self.add_check("noise_suppression", "Шумоподавление")
        noise_selector = QComboBox()
        for mode, name in NOISE_MODES.items():
            noise_selector.addItem(name, mode)
        noise_selector.setCurrentIndex(noise_selector.findData(self.config.noise_mode))
        self.widgets["noise_mode"] = noise_selector
        self.form.addRow("Режим шумоподавления", noise_selector)
        ref = self.add_combo("reference", "Опорный сигнал динамиков", ["", *references])
        if self.config.reference and ref.currentText() != self.config.reference:
            ref.addItem(self.config.reference)
            ref.setCurrentText(self.config.reference)
        self.add_check("bypass", "Передавать исходный голос при выключенном фильтре")
        self.add_check("cable_exclusive_opt_in", "Выделенный вывод VB-CABLE для демонстрации экрана")
        self.form = self.add_tab("Горячие клавиши")
        self.add_check("effect_hotkeys", "Включить глобальные горячие клавиши")
        self.form.addRow(label("Нажмите клавишу или сочетание в нужном поле. Глобальная клавиша действует и в других приложениях.", "muted", True))
        self.hotkey_error = label("", "muted", True)
        self.form.addRow(self.hotkey_error)
        for name, description in HOTKEY_ACTIONS.items():
            sequence = QKeySequence.fromString(self.config.hotkeys.get(name, ""), QKeySequence.SequenceFormat.PortableText)
            editor = QKeySequenceEdit(sequence)
            editor.setMaximumSequenceLength(1)
            editor.setClearButtonEnabled(True)
            editor.setAccessibleName(description)
            editor.keySequenceChanged.connect(lambda _: self.hotkey_error.clear())
            self.hotkey_widgets[name] = editor
            self.form.addRow(description, editor)
        reset = QPushButton("Восстановить клавиши по умолчанию")
        reset.clicked.connect(self.reset_hotkeys)
        self.form.addRow(reset)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def add_tab(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)
        scroll.setWidget(content)
        self.tabs.addTab(scroll, title)
        return form

    def reset_hotkeys(self):
        for name, editor in self.hotkey_widgets.items():
            editor.setKeySequence(QKeySequence.fromString(DEFAULT_HOTKEYS.get(name, "")))

    def add_combo(self, name, title, choices):
        box = combo(map(str, choices), str(getattr(self.config, name)))
        self.widgets[name] = box
        self.form.addRow(title, box)
        return box

    def add_spin(self, name, title, minimum, maximum, step=1):
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setValue(getattr(self.config, name))
        self.widgets[name] = spin
        self.form.addRow(title, spin)

    def add_check(self, name, title):
        box = QCheckBox(title)
        box.setChecked(getattr(self.config, name))
        self.widgets[name] = box
        self.form.addRow(box)

    def change_preset(self, name):
        for key, value in PRESETS[name].items():
            widget = self.widgets[key]
            if isinstance(widget, QComboBox):
                widget.setCurrentText(str(value))
            else:
                widget.setValue(value)

    def save(self):
        for key, widget in self.widgets.items():
            if isinstance(widget, QComboBox):
                raw = widget.currentData() if key in ("model", "noise_mode") else widget.currentText()
                value = int(raw) if isinstance(getattr(self.config, key), int) else raw
            else:
                value = widget.value() if isinstance(widget, QSpinBox) else widget.isChecked()
            setattr(self.config, key, value)
        self.config.hotkeys = {
            name: editor.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
            for name, editor in self.hotkey_widgets.items() if name in ("filter", "overlay") or not editor.keySequence().isEmpty()
        }
        try:
            self.parent().check_hotkeys(self.config)
        except ValueError as exc:
            self.tabs.setCurrentIndex(self.tabs.count() - 1)
            self.hotkey_error.setText(str(exc))
            return
        if (self.config.model == "wesep") != (self.parent().config.model == "wesep"):
            self.config.voice_profile = ""
        if self.config.echo and not self.config.reference:
            QMessageBox.warning(self, "Нужен опорный вход", "Выберите запись сигнала динамиков для эхоподавления.")
            return
        try:
            set_autostart(self.startup.isChecked())
            self.config.save()
        except OSError as exc:
            QMessageBox.warning(self, "Сохранение настроек", str(exc))
            return
        self.accept()


def driver_dialog(parent):
    window = QDialog(parent)
    window.setWindowTitle("Настройка виртуального микрофона")
    window.setMinimumWidth(600)
    box = QVBoxLayout(window)
    box.setSpacing(14)
    box.addWidget(label("Personal Voice Microphone", "section"))
    instructions = (
        "1. Скачайте VB-CABLE с официального сайта. Распакуйте архив, запустите VBCABLE_Setup_x64.exe от имени администратора и выберите Install Driver. Перезагрузите Windows, если установщик попросит.",
        "2. Откройте вкладку «Запись» в панели звука. В свойствах записи CABLE Output на вкладке «Общие» задайте имя Personal Voice Microphone. Оставьте CABLE Input устройством воспроизведения кабеля.",
        "3. В программе выберите CABLE Input как выход, а в Discord, OBS и других приложениях выберите Personal Voice Microphone как микрофон. Для системного звука оставьте обычные динамики или наушники.",
    )
    for step in instructions:
        box.addWidget(label(step, "", True))
    row = QHBoxLayout()
    TestDialog.add_button(row, "Официальный сайт VB-CABLE", lambda: QDesktopServices.openUrl(QUrl(DRIVER_URL)))
    TestDialog.add_button(row, "Панель звука Windows", sound_settings)
    TestDialog.add_button(row, "Готово", window.accept)
    box.addLayout(row)
    window.exec()
