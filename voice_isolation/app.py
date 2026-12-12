import argparse
import ctypes
import hashlib
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import psutil
from PySide6.QtCore import QLockFile, QSize, Qt, QThreadPool, QTimer
from PySide6.QtGui import QActionGroup
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QApplication, QBoxLayout, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLineEdit, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QSystemTrayIcon, QVBoxLayout, QWidget,
)

from . import __version__
from .audio import AudioEngine, corresponding_input, devices, select
from .effect_access import EffectAccess
from .icons import microphone_icon
from .hotkeys import hotkey_bindings
from .models import MODEL_DIR, available_profiles, download_models, load_profile, model_ready, profile_path
from .platform_windows import (
    WM_HOTKEY, EffectHotkeys, GpuStats, autostart_enabled, driver_error, set_autostart,
    set_taskbar_identity,
)
from .settings import APP_NAME, DATA, HOTKEY_ACTIONS, NOISE_MODES, PRESETS, VOICE_EFFECT_GROUPS, VOICE_EFFECTS, Settings, configure_logging
from .ui import EnrollmentDialog, Job, SettingsDialog, SoundOverlay, TestDialog, apply_theme, card, driver_dialog, label

LOG = logging.getLogger(__name__)


class Window(QMainWindow):
    def __init__(self, config, *, enable_hotkeys=True):
        super().__init__()
        self.config = config
        self.engine = AudioEngine()
        self.effect_access = EffectAccess.load(DATA)
        self.effects_unlocked = self.effect_access.is_active()
        self.engine.set_voice_controls(*self.voice_controls())
        self.slider_save = QTimer(self)
        self.slider_save.setSingleShot(True)
        self.slider_save.timeout.connect(self.save_settings)
        self.hotkeys = EffectHotkeys() if enable_hotkeys else None
        self.enabled = False
        self.muted = config.remember and config.last_muted
        self.closing = False
        self.restart = False
        self.device_refresh = False
        self.job = None
        self.dialog_open = False
        self.entries = []
        self.gpu = GpuStats()
        self.process = psutil.Process()
        self.cable_ms = None
        self.state = ""
        self.status_override = ""
        self.sound_overlay = SoundOverlay()
        self.qt_devices = QMediaDevices(self)
        self.default_audio_input = self.qt_devices.defaultAudioInput().id()
        self.default_audio_output = self.qt_devices.defaultAudioOutput().id()
        self.qt_devices.audioInputsChanged.connect(self.audio_devices_changed)
        self.qt_devices.audioOutputsChanged.connect(self.audio_devices_changed)
        self.setWindowTitle(APP_NAME)
        self.create_interface()
        self.resize(1060, 820)
        self.setMinimumSize(800, 630)
        self.create_tray()
        self.update_hotkeys()
        self.update_choices()
        self.refresh_devices()
        self.profile_status()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)
        self.timer.start(120)
        self.resources_timer = QTimer(self)
        self.resources_timer.timeout.connect(self.update_resources)
        self.resources_timer.start(1000)
        self.update_status()
        self.update_resources()

    def create_interface(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 18, 24, 14)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.setSpacing(14)
        logo = label("")
        logo.setPixmap(microphone_icon().pixmap(QSize(48, 48), self.devicePixelRatioF()))
        header.addWidget(logo)
        title = QVBoxLayout()
        title.setSpacing(2)
        title.addWidget(label(APP_NAME, "title"))
        title.addWidget(label("Виртуальный микрофон", "muted"))
        header.addLayout(title, 1)
        self.button(header, "Настройки", self.open_settings)
        self.menu_button = QPushButton("Меню")
        header.addWidget(self.menu_button)
        layout.addLayout(header)

        state, state_layout = card()
        state.setProperty("surface", "hero")
        state_row = QHBoxLayout()
        state_row.setSpacing(12)
        self.status_lamp = QFrame()
        self.status_lamp.setProperty("signal", "off")
        self.status_lamp.setFixedSize(10, 10)
        state_row.addWidget(self.status_lamp, 0, Qt.AlignmentFlag.AlignVCenter)
        state_text = QVBoxLayout()
        self.status = label("Фильтрация выключена", "section", True)
        self.status_hint = label("", "muted", True)
        state_text.addWidget(self.status)
        state_text.addWidget(self.status_hint)
        state_row.addLayout(state_text, 1)
        self.mute_button = self.button(state_row, "Отключить микрофон", self.toggle_mute)
        self.noise_button = QPushButton("Шумоподавление")
        self.noise_button.setCheckable(True)
        self.update_noise_tooltip()
        self.noise_button.clicked.connect(self.set_noise_suppression)
        state_row.addWidget(self.noise_button)
        self.filter_button = self.button(state_row, "Включить фильтрацию", self.toggle_filter, primary=True)
        state_layout.addLayout(state_row)
        layout.addWidget(state)

        self.studio = studio = QHBoxLayout()
        studio.setSpacing(13)
        voice_card, voice_layout = card()
        voice_layout.addWidget(label("Голос", "section"))
        controls = QHBoxLayout()
        self.preset_button = QPushButton()
        self.effect_button = QPushButton()
        controls.addWidget(self.preset_button)
        controls.addWidget(self.effect_button)
        controls.addStretch(1)
        voice_layout.addLayout(controls)
        voice = QGridLayout()
        self.pitch_slider, self.pitch_value = self.add_voice_slider(voice, 0, "Высота голоса", -12, 12, self.config.pitch_shift)
        self.strength_slider, self.strength_value = self.add_voice_slider(voice, 1, "Сила эффекта", 0, 100, self.config.effect_strength)
        self.reset_voice_button = QPushButton("Сбросить")
        self.reset_voice_button.clicked.connect(self.reset_voice_controls)
        voice.addWidget(self.reset_voice_button, 0, 3, 2, 1)
        voice.setColumnStretch(1, 1)
        voice_layout.addLayout(voice)
        self.update_voice_sliders()
        studio.addWidget(voice_card, 3)

        test_card, test_layout = card()
        test_layout.addWidget(label("Прослушивание", "section"))
        self.monitor_outputs = QComboBox()
        self.monitor_outputs.setAccessibleName("Устройство прослушивания")
        self.monitor_outputs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.monitor_outputs.setMinimumContentsLength(16)
        self.monitor_outputs.currentIndexChanged.connect(self.select_monitor_device)
        test_layout.addWidget(self.monitor_outputs)
        test_controls = QHBoxLayout()
        self.monitor_button = self.button(test_controls, "Слушать выход", self.toggle_monitor)
        self.monitor_button.setProperty("accentOutline", True)
        self.test_button = self.button(test_controls, "Проверить микрофон", self.open_test)
        test_layout.addLayout(test_controls)
        self.monitor_hint = label("", "muted", True)
        test_layout.addWidget(self.monitor_hint)
        studio.addWidget(test_card, 2)
        layout.addLayout(studio)

        device_card, device_layout = card()
        device_header = QHBoxLayout()
        device_header.addWidget(label("Маршрутизация", "section"), 1)
        device_layout.addLayout(device_header)
        form = QGridLayout()
        self.microphones = QComboBox()
        self.cables = QComboBox()
        self.microphones.currentIndexChanged.connect(self.select_devices)
        self.cables.currentIndexChanged.connect(self.select_devices)
        for i, (title_, widget) in enumerate((("Физический микрофон", self.microphones), ("Выход в виртуальный микрофон", self.cables))):
            widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(16)
            form.addWidget(label(title_, "muted"), 0, i)
            form.addWidget(widget, 1, i)
            form.setColumnStretch(i, 1)
        device_layout.addLayout(form)
        self.device_hint = label("", "muted", True)
        device_layout.addWidget(self.device_hint)
        layout.addWidget(device_card)

        dashboard = QHBoxLayout()
        dashboard.setSpacing(13)
        meters, meter_layout = card()
        meter_layout.addWidget(label("Сигнал", "section"))
        self.levels = []
        levels = QGridLayout()
        levels.setHorizontalSpacing(18)
        levels.setVerticalSpacing(9)
        for i, caption in enumerate(("Вход · физический микрофон", "Выход · обработанный звук", "Голос владельца", "Посторонняя речь · оценка")):
            levels.addWidget(label(caption, "muted", True), i // 2 * 2, i % 2)
            meter = QProgressBar()
            meter.setRange(0, 100)
            meter.setTextVisible(False)
            meter.setAccessibleName(caption)
            meter.setFixedHeight(8)
            meter.setValue(0)
            meter.setProperty("channel", ("input", "output", "owner", "other")[i])
            levels.addWidget(meter, i // 2 * 2 + 1, i % 2)
            levels.setColumnStretch(i % 2, 1)
            self.levels.append(meter)
        meter_layout.addLayout(levels)
        meter_layout.addStretch(1)
        dashboard.addWidget(meters, 3)
        stats, stats_layout = card()
        stats_layout.addWidget(label("Производительность", "section"))
        grid = QGridLayout()
        grid.setVerticalSpacing(2)
        self.stats = []
        for i, title_ in enumerate(("Задержка до кабеля", "CPU приложения", "GPU приложения", "Память приложения")):
            caption = label(title_, "muted")
            if i == 0:
                self.delay_label = caption
            grid.addWidget(caption, i // 2 * 2, i % 2)
            stat = label("—", "stat")
            grid.addWidget(stat, i // 2 * 2 + 1, i % 2)
            self.stats.append(stat)
        stats_layout.addLayout(grid)
        self.dropouts = label("Пропуски за поток  0", "muted")
        stats_layout.addWidget(self.dropouts)
        dashboard.addWidget(stats, 2)
        layout.addLayout(dashboard)

        profile_card, profile_layout = card()
        profile_row = QHBoxLayout()
        self.profile_hint = label("", "section", True)
        self.profile_hint.setTextFormat(Qt.TextFormat.PlainText)
        profile_row.addWidget(self.profile_hint, 1)
        self.enroll_button = self.button(profile_row, "Зарегистрировать голос", lambda: self.enroll(identifier=""))
        self.profile_menu_button = QPushButton("Профили голоса")
        profile_row.addWidget(self.profile_menu_button)
        profile_layout.addLayout(profile_row)
        layout.addWidget(profile_card)

        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(label(__version__, "muted"))
        layout.addLayout(footer)
        layout.addStretch(1)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QBoxLayout.Direction.TopToBottom if event.size().width() < 980 else QBoxLayout.Direction.LeftToRight
        self.studio.setDirection(direction)

    @staticmethod
    def button(layout, text, action, primary=False):
        button = QPushButton(text)
        if primary:
            button.setProperty("primary", True)
        button.clicked.connect(lambda checked=False: action())
        layout.addWidget(button)
        return button

    def add_voice_slider(self, layout, row, title, minimum, maximum, value):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setAccessibleName(title)
        slider.setRange(minimum, maximum)
        slider.setSingleStep(1)
        slider.setPageStep(1 if minimum < 0 else 10)
        slider.setValue(value)
        slider.valueChanged.connect(self.voice_slider_changed)
        if minimum < 0:
            slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            slider.setTickInterval(12)
            number = QSpinBox()
            number.setRange(minimum, maximum)
            number.setSuffix(" пт")
            number.setKeyboardTracking(False)
            number.setAccessibleName("Высота голоса в полутонах")
            number.setValue(value)
            number.valueChanged.connect(slider.setValue)
        else:
            number = label("", "muted")
        number.setMinimumWidth(72)
        layout.addWidget(label(title), row, 0)
        layout.addWidget(slider, row, 1)
        layout.addWidget(number, row, 2)
        return slider, number

    def voice_controls(self):
        if self.effects_unlocked:
            return self.config.effect, self.config.pitch_shift, self.config.effect_strength
        return "off", 0, 100

    def apply_voice_controls(self):
        # Close the effects-only route before removing its last active effect.
        if not self.enabled and not self.output_without_filter():
            self.engine.set_mode(False, self.muted, False)
        self.engine.set_voice_controls(*self.voice_controls())
        self.apply_mode()

    def output_without_filter(self):
        effect, pitch, strength = self.voice_controls()
        return self.config.bypass or self.config.noise_suppression or pitch != 0 or (effect != "off" and strength > 0)

    def set_noise_suppression(self, enabled):
        self.config.noise_suppression = enabled
        if not self.enabled and not self.output_without_filter():
            self.engine.set_mode(False, self.muted, False)
        self.engine.noise_suppression = enabled
        self.apply_mode()
        self.save_settings()

    def update_noise_tooltip(self):
        name = NOISE_MODES[self.config.noise_mode]
        self.noise_button.setText(name if self.config.noise_mode == "voice" else "Шумоподавление")
        self.noise_button.setToolTip(f"Режим «{name}». Сменить режим можно в настройках звука.")

    def update_voice_sliders(self):
        self.pitch_value.setValue(self.config.pitch_shift)
        self.strength_value.setText(f"{self.config.effect_strength}%")

    def voice_slider_changed(self):
        self.config.pitch_shift = self.pitch_slider.value()
        self.config.effect_strength = self.strength_slider.value()
        self.update_voice_sliders()
        self.apply_voice_controls()
        self.slider_save.start(220)

    def reset_voice_controls(self):
        self.pitch_slider.setValue(0)
        self.strength_slider.setValue(100)

    def create_tray(self):
        self.tray = QSystemTrayIcon(self)
        self.tray_icons = {state: microphone_icon(color, muted=state == "muted") for state, color in {
            "on": "#81e3a3", "off": "#8c9b93", "muted": "#ff9a9f", "error": "#f78680",
            "loading": "#f2cb75", "bypass": "#94bfdc", "effect": "#c5b5fb",
        }.items()}
        self.setWindowIcon(self.tray_icons["on"])
        self.tray.setIcon(self.tray_icons["off"])
        microphone = QMenu("Микрофон", self)
        self.tray_filter = microphone.addAction("Фильтрация")
        self.tray_filter.setCheckable(True)
        self.tray_filter.triggered.connect(self.set_filter)
        self.tray_mute = microphone.addAction("Микрофон отключён")
        self.tray_mute.setCheckable(True)
        self.tray_mute.triggered.connect(self.set_muted)

        self.profiles_menu = QMenu("Профили голоса", self)
        self.profile_menu_button.setMenu(self.profiles_menu)
        self.preset_menu = QMenu("Режимы фильтрации", self)
        self.preset_button.setMenu(self.preset_menu)
        self.preset_actions = self.choice_actions(self.preset_menu, {name: name for name in PRESETS}, self.select_preset)
        self.effects_menu = QMenu("Изменение голоса", self)
        self.effect_button.setMenu(self.effects_menu)
        self.unlock_effects_action = self.effects_menu.addAction("Ввести код активации…", self.unlock_effects)
        self.effects_menu.addSeparator()
        effect_group = QActionGroup(self.effects_menu)
        self.effect_actions = {}
        for caption, choices in VOICE_EFFECT_GROUPS:
            menu = self.effects_menu.addMenu(caption) if caption else self.effects_menu
            self.effect_actions.update(self.choice_actions(menu, choices, self.set_effect, effect_group))
        self.effects_menu.addSeparator()
        self.next_effect_action = self.effects_menu.addAction("Следующий эффект", self.cycle_effect)
        self.effects_menu.addAction("Настроить горячие клавиши…", lambda: self.open_settings(hotkeys=True))
        self.hotkeys_notice = self.effects_menu.addAction("Некоторые горячие клавиши недоступны")
        self.hotkeys_notice.setEnabled(False)

        service = QMenu("Обслуживание", self)
        service.addAction("Обновить аудиоустройства", self.ask_refresh)
        service.addAction("Настроить VB-CABLE", self.open_driver)
        self.download_action = service.addAction("Загрузить нейросеть", self.download)
        service.addAction("Журнал приложения", self.open_log)
        self.sound_overlay_action = service.addAction("Панель звука", self.toggle_sound_overlay)
        self.sound_overlay_action.setCheckable(True)
        service.addSeparator()
        self.startup_action = service.addAction("Запускать вместе с Windows")
        self.startup_action.setCheckable(True)
        self.startup_action.triggered.connect(self.change_startup)

        main_menu = QMenu(self)
        main_menu.addAction("Настройки", self.open_settings)
        main_menu.addMenu(service)
        self.menu_button.setMenu(main_menu)
        tray_menu = QMenu(self)
        tray_menu.addAction("Открыть программу", self.bring_to_front)
        tray_menu.addSeparator()
        for submenu in (microphone, self.profiles_menu, self.preset_menu, self.effects_menu):
            tray_menu.addMenu(submenu)
        tray_menu.addSeparator()
        tray_menu.addAction("Настройки", self.open_settings)
        tray_menu.addMenu(service)
        tray_menu.addSeparator()
        tray_menu.addAction("Завершить программу", self.quit)
        self.tray.setContextMenu(tray_menu)
        self.tray.activated.connect(self.tray_activated)
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

    @staticmethod
    def choice_actions(menu, choices, select_action, group=None):
        if group is None:
            group = QActionGroup(menu)
            group.setObjectName("choices")
        actions = {}
        for key, title in choices.items():
            action = menu.addAction(title.replace("&", "&&"))
            action.setCheckable(True)
            action.triggered.connect(lambda checked, value=key: select_action(value) if checked else None)
            group.addAction(action)
            actions[key] = action
        return actions

    def update_hotkeys(self):
        unavailable = False
        active = {}
        if self.hotkeys is not None:
            if self.config.effect_hotkeys:
                try:
                    bindings = hotkey_bindings(self.config.hotkeys)
                    unavailable = bool(self.hotkeys.configure(int(self.winId()), bindings))
                    active = self.hotkeys.bindings
                except ValueError as exc:
                    LOG.warning("Горячие клавиши недоступны: %s", exc)
                    self.hotkeys.close()
                    unavailable = True
            else:
                self.hotkeys.close()
        for name, item in {"next": self.next_effect_action, **self.effect_actions}.items():
            keys = f"\t{self.config.hotkeys[name]}" if name in active else ""
            item.setText(HOTKEY_ACTIONS[name] + keys)
        shortcut = self.config.hotkeys["filter"] if "filter" in active else ""
        self.tray_filter.setText(f"Фильтрация\t{shortcut}" if shortcut else "Фильтрация")
        self.filter_button.setToolTip(shortcut)
        overlay_keys = f"\t{self.config.hotkeys['overlay']}" if "overlay" in active else ""
        self.sound_overlay_action.setText("Панель звука" + overlay_keys)
        self.hotkeys_notice.setVisible(unavailable)

    def check_hotkeys(self, config):
        bindings = hotkey_bindings(config.hotkeys)
        if self.hotkeys is not None and config.effect_hotkeys:
            occupied = self.hotkeys.occupied(int(self.winId()), bindings)
            if occupied is not None:
                raise ValueError(f"{config.hotkeys[occupied]} недоступно в Windows. Выберите другое сочетание.")

    def update_choices(self):
        self.preset_actions[self.config.preset].setChecked(True)
        effect, _, _ = self.voice_controls()
        self.effect_actions[effect].setChecked(True)
        self.preset_button.setText(f"Режим · {self.config.preset}")
        self.effect_button.setText(f"Эффект · {VOICE_EFFECTS[effect]}" if self.effects_unlocked else "Эффекты заблокированы")
        self.unlock_effects_action.setVisible(not self.effects_unlocked)
        for control in (self.pitch_slider, self.pitch_value, self.strength_slider, self.reset_voice_button):
            control.setEnabled(self.effects_unlocked)

    def ensure_effect_access(self):
        if self.effects_unlocked:
            return True
        self.bring_to_front()
        title = "Активация эффектов"
        if not self.effect_access.verifier:
            QMessageBox.information(self, title, "Для активации нужна сборка с данными проверки кода.")
            return False
        code, accepted = QInputDialog.getText(
            self, title, "Введите код. Активация сохранится для этой учётной записи Windows.", QLineEdit.EchoMode.Password,
        )
        if not accepted:
            return False
        try:
            self.effects_unlocked = self.effect_access.activate(code)
        except OSError:
            LOG.exception("Не удалось сохранить активацию эффектов")
            QMessageBox.warning(self, title, "Не удалось сохранить активацию.")
            return False
        if not self.effects_unlocked:
            QMessageBox.warning(self, title, "Неверный код.")
        return self.effects_unlocked

    def unlock_effects(self):
        if self.ensure_effect_access():
            self.apply_voice_controls()
            self.update_choices()

    def select_preset(self, name):
        if self.dialog_open or self.job or self.config.preset == name:
            return
        if self.enabled and not self.muted and self.config.model == "wesep":
            candidate = replace(self.config)
            candidate.use_preset(name)

            def ready(_):
                self.job = None
                self.status_override = ""
                self.apply_preset(name)

            def failed(message):
                self.job = None
                self.status_override = message
                self.update_choices()

            self.status_override = f"Подготовка режима «{name}»…"
            self.job = Job(lambda _: self.engine.prepare_wesep(candidate))
            self.job.signals.done.connect(ready)
            self.job.signals.error.connect(failed)
            QThreadPool.globalInstance().start(self.job)
            return
        self.apply_preset(name)

    def apply_preset(self, name):
        self.config.use_preset(name)
        self.save_settings()
        self.update_choices()
        if self.enabled or self.output_without_filter():
            self.reconfigure()

    def set_effect(self, effect):
        if self.closing or QApplication.activeModalWidget():
            self.update_choices()
            return
        if not self.effects_unlocked and (effect == "off" or not self.ensure_effect_access()):
            self.update_choices()
            return
        if self.config.effect != effect:
            self.config.effect = effect
            self.save_settings()
        self.apply_voice_controls()
        self.update_choices()

    def cycle_effect(self):
        effects = tuple(VOICE_EFFECTS)
        self.set_effect(effects[(effects.index(self.voice_controls()[0]) + 1) % len(effects)])

    def tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.bring_to_front()

    def bring_to_front(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def refresh_devices(self, reinitialize=False):
        try:
            self.entries, default, _ = devices(refresh=reinitialize)
        except Exception as exc:
            LOG.exception("Не удалось обновить список аудиоустройств")
            self.device_hint.setText(str(exc))
            return
        for widget, picked, direction, virtual, blank in (
            (self.microphones, self.config.microphone, "inputs", False, "По умолчанию в Windows"),
            (self.cables, self.config.cable, "outputs", True, "Автоматически (VB-CABLE)"),
            (self.monitor_outputs, self.config.monitor_device, "outputs", False, "Системный выход прослушивания"),
        ):
            widget.blockSignals(True)
            widget.clear()
            widget.addItem(blank, "")
            for device in self.entries:
                if getattr(device, direction) and (device.virtual if virtual else device.physical):
                    widget.addItem(device.name, device.name)
            if picked and widget.findData(picked) < 0:
                widget.addItem(f"{picked} · недоступно", picked)
            widget.setCurrentIndex(max(0, widget.findData(picked)))
            widget.blockSignals(False)
        capture = select(self.entries, self.config.microphone, default, "inputs", False)
        cable = select(self.entries, self.config.cable, -1, "outputs", True)
        if capture is None:
            self.device_hint.setText("Подключите физический микрофон или выберите другой вход.")
        elif cable is None:
            self.device_hint.setText(driver_error())
        else:
            other_side = corresponding_input(cable, self.entries)
            suffix = f"Выберите {APP_NAME} в приложении связи." if other_side and APP_NAME.casefold() in other_side.name.casefold() else f"Переименуйте запись CABLE Output в {APP_NAME} в панели звука."
            self.device_hint.setText(suffix)

    def ask_refresh(self):
        self.device_refresh = True
        if self.engine.busy:
            self.engine.reconnect()

    def audio_devices_changed(self):
        default_input = self.qt_devices.defaultAudioInput().id()
        default_output = self.qt_devices.defaultAudioOutput().id()
        follow_input = not self.config.microphone and default_input != self.default_audio_input
        follow_output = self.engine.monitoring and not self.config.monitor_device and default_output != self.default_audio_output
        self.default_audio_input = default_input
        self.default_audio_output = default_output
        if follow_input or follow_output:
            self.ask_refresh()
        else:
            self.device_refresh = True

    def select_devices(self):
        self.config.microphone = self.microphones.currentData() or ""
        self.config.cable = self.cables.currentData() or ""
        self.cable_ms = None
        self.save_settings()
        self.refresh_devices()
        self.reconfigure()

    def select_monitor_device(self):
        self.config.monitor_device = self.monitor_outputs.currentData() or ""
        self.save_settings()
        if self.engine.monitoring:
            self.engine.set_monitor(self.config.monitor_device)

    def toggle_monitor(self):
        if self.engine.monitoring:
            self.engine.set_monitor(None)
        elif not (self.muted or self.dialog_open or self.job) and (self.enabled or self.output_without_filter()):
            self.engine.set_monitor(self.config.monitor_device)
        self.update_status()

    def reconfigure(self):
        self.engine.set_mode(False, True, False)
        self.engine.stop()
        self.restart = True

    def apply_mode(self):
        without_filter = not self.enabled and self.output_without_filter()
        self.engine.set_mode(self.enabled, self.muted, without_filter)
        wants_stream = not self.muted and (self.enabled or without_filter)
        if self.engine.busy and not wants_stream:
            self.engine.stop()
        if wants_stream and self.engine.busy and self.engine.stopping:
            self.restart = True
        if wants_stream and not (self.engine.busy or self.dialog_open or self.job):
            self.engine.start(self.config)

    def set_filter(self, enabled):
        if self.dialog_open or self.job:
            return
        if enabled:
            try:
                load_profile(precision=self.config.model, identifier=self.config.voice_profile)
                if not model_ready(self.config.model):
                    raise ValueError("Сначала загрузите выбранную нейросеть")
                if psutil.virtual_memory().available < 300 * 2 ** 20:
                    raise ValueError("Для загрузки модели нужно освободить оперативную память")
            except (OSError, ValueError) as exc:
                self.status_override = str(exc)
                self.update_status()
                return
        self.status_override = ""
        self.enabled = enabled
        if not enabled and not self.output_without_filter():
            self.engine.set_monitor(None)
        self.save_settings()
        self.apply_mode()

    def set_muted(self, muted):
        if self.dialog_open:
            return
        self.status_override = ""
        self.muted = muted
        self.save_settings()
        self.apply_mode()

    def toggle_filter(self):
        self.set_filter(not self.enabled)

    def toggle_sound_overlay(self):
        if self.sound_overlay.isVisible():
            self.sound_overlay.hide()
        else:
            self.sound_overlay.show_on_primary_screen()
            self.update_status()
        self.sound_overlay_action.setChecked(self.sound_overlay.isVisible())

    def toggle_mute(self):
        self.set_muted(not self.muted)

    def save_settings(self):
        self.config.last_enabled = self.enabled
        self.config.last_muted = self.muted
        try:
            self.config.save()
        except OSError as exc:
            LOG.exception("Не удалось сохранить настройки")
            self.status_override = f"Настройки не сохранены. {exc}"

    def update_status(self):
        if self.device_refresh and not self.dialog_open and not self.job:
            self.device_refresh = False
            self.refresh_devices(reinitialize=not self.engine.busy)
        if self.restart and not self.engine.busy and not self.dialog_open and not self.job:
            self.restart = False
            self.apply_mode()
        state = self.engine.telemetry
        display, caption = state.state, state.status
        if not self.engine.busy and display == "error" and self.enabled:
            self.engine.set_mode(False, True, False)
            self.enabled = False
            self.save_settings()
        if self.status_override:
            caption = self.status_override
            display = "error" if self.job is None else "loading"
        elif self.muted:
            display, caption = "muted", "Микрофон отключён"
        elif display == "off":
            caption = "Фильтрация выключена · тишина"
        effect, pitch, strength = self.voice_controls()
        effect_active = (pitch != 0 or (effect != "off" and strength > 0)) and display in ("on", "bypass")
        if display == "bypass" and effect_active and not self.status_override:
            caption = "Эффекты без фильтрации"
        icon_state = "effect" if effect_active else display
        if icon_state != self.state:
            self.tray.setIcon(self.tray_icons[icon_state])
            self.status_lamp.setProperty("signal", icon_state)
            style = self.status_lamp.style()
            style.unpolish(self.status_lamp)
            style.polish(self.status_lamp)
            self.state = icon_state
        effect_name = VOICE_EFFECTS[effect] if effect != "off" else "Изменена высота"
        effect_hint = f" · {effect_name}" if effect_active else ""
        self.tray.setToolTip(f"{APP_NAME}\n{caption}{effect_hint}"[:120])
        self.status.setText(caption)
        hint = " · ".join(value for value in (
            state.compute, state.voice, f"Кабель {self.cable_ms:.0f} мс" if self.cable_ms is not None else "",
            "VB-CABLE · выделенный" if state.cable_exclusive else "VB-CABLE · общий" if display in ("on", "bypass") else "",
        ) if value)
        self.status_hint.setText(hint)
        self.status_hint.setVisible(bool(hint))
        self.filter_button.setText("Выключить фильтрацию" if self.enabled else "Включить фильтрацию")
        self.mute_button.setText("Включить микрофон" if self.muted else "Отключить микрофон")
        usable = self.job is None and not self.dialog_open
        self.noise_button.setChecked(self.config.noise_suppression)
        self.noise_button.setEnabled(usable)
        self.filter_button.setEnabled(usable)
        self.tray_filter.setEnabled(usable)
        self.tray_filter.setChecked(self.enabled)
        self.tray_mute.setChecked(self.muted)
        self.tray_mute.setEnabled(not self.dialog_open)
        for menu in (self.profiles_menu, self.preset_menu):
            menu.menuAction().setEnabled(usable)
        self.preset_button.setEnabled(usable)
        self.profile_menu_button.setEnabled(usable)
        self.enroll_button.setEnabled(usable)
        self.test_button.setEnabled(usable)
        listening = self.engine.monitoring
        can_listen = not self.muted and (self.enabled or self.output_without_filter())
        self.monitor_button.setText("Остановить прослушивание" if listening else "Слушать выход")
        self.monitor_button.setEnabled(listening or (usable and can_listen))
        self.monitor_outputs.setEnabled(usable)
        if listening:
            monitor_hint = self.engine.monitor_status if can_listen else "Прослушивание приостановлено"
            if can_listen and monitor_hint.startswith("Прослушивание · "):
                monitor_hint += ". Системный звук демонстрации может включать ваш голос."
        else:
            monitor_hint = "Для проверки используйте наушники" if can_listen else "Сигнал в виртуальный микрофон не передаётся"
        self.monitor_hint.setText(monitor_hint)
        self.download_action.setEnabled(usable)
        for meter, amount in zip(self.levels, (100 + state.source_db * 1.45, 100 + state.output_db * 1.45, state.owner * 100, state.other * 100)):
            meter.setValue(round(max(0, min(100, amount))))
        value = state.latency_ms
        if value is not None and self.cable_ms is not None:
            self.delay_label.setText("До виртуального микрофона")
            self.stats[0].setText(f"≈ {value + self.cable_ms:.0f} мс")
        else:
            self.delay_label.setText("Задержка до кабеля")
            self.stats[0].setText(f"{value:.0f} мс" if value is not None else "—")
        self.dropouts.setText(f"Пропуски за поток  {state.xruns}")
        self.sound_overlay.update_stats(state)

    def update_resources(self):
        cpu = self.process.cpu_percent() / max(1, psutil.cpu_count() or 1)
        self.stats[1].setText(f"{cpu:.1f}%")
        self.stats[2].setText(self.gpu.utilization())
        self.stats[3].setText(f"{self.process.memory_info().rss / 2**20:.0f} МБ")
        try:
            startup = autostart_enabled()
        except OSError as exc:
            LOG.warning("Не удалось прочитать автозагрузку: %s", exc)
            return
        self.startup_action.setChecked(startup)

    def open_settings(self, *, hotkeys=False):
        if self.dialog_open or self.job or QApplication.activeModalWidget():
            return
        self.bring_to_front()
        dialog = SettingsDialog(self.config, [item.name for item in self.entries if item.inputs], self)
        if hotkeys:
            dialog.tabs.setCurrentIndex(dialog.tabs.count() - 1)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            previous = self.config
            self.config = dialog.config
            self.engine.noise_mode = self.config.noise_mode
            self.update_noise_tooltip()
            apply_theme(QApplication.instance(), self.config.theme)
            self.status_override = ""
            if self.config.audio_changed(previous):
                self.cable_ms = None
                self.reconfigure()
            self.profile_status()
            self.update_hotkeys()
            self.update_choices()
            self.update_resources()

    def open_driver(self):
        driver_dialog(self)
        self.ask_refresh()

    def change_startup(self, enabled):
        try:
            set_autostart(enabled)
            self.update_resources()
        except OSError as exc:
            LOG.exception("Не удалось изменить автозагрузку")
            self.status_override = str(exc)

    def profile_status(self):
        self.profiles = available_profiles(self.config.model)
        selected = self.config.voice_profile
        name = self.profiles.get(selected)
        self.profile_hint.setText(f"Голосовой профиль · {name}" if name else "Зарегистрируйте или выберите голосовой профиль")
        self.enroll_button.setVisible(name is None)
        menu = self.profiles_menu
        previous = menu.findChild(QActionGroup, "choices")
        menu.clear()
        if previous is not None:
            previous.deleteLater()
        actions = self.choice_actions(menu, self.profiles, self.select_voice_profile)
        if name is not None:
            actions[selected].setChecked(True)
        if actions:
            menu.addSeparator()
        menu.addAction("Новый профиль…", self.new_voice_profile)
        if name is not None:
            management = menu.addMenu("Текущий профиль")
            management.addAction("Дополнить образцами", lambda: self.enroll(True))
            management.addAction("Записать заново", self.enroll)
            management.addSeparator()
            management.addAction("Удалить профиль…", self.remove_profile)

    def select_voice_profile(self, identifier):
        if self.dialog_open or self.job or identifier == self.config.voice_profile:
            return
        try:
            load_profile(precision=self.config.model, identifier=identifier)
        except ValueError as exc:
            self.status_override = str(exc)
            self.profile_status()
            return
        self.config.voice_profile = identifier
        self.status_override = ""
        self.save_settings()
        self.profile_status()
        if self.enabled:
            self.reconfigure()

    def new_voice_profile(self):
        if self.dialog_open or self.job or QApplication.activeModalWidget():
            return
        self.bring_to_front()
        name, accepted = QInputDialog.getText(self, "Новый голосовой профиль", "Имя профиля")
        if not accepted:
            return
        name = name.strip()
        existing = {"основной", *(value.casefold() for value in self.profiles.values())}
        if not 1 <= len(name) <= 40 or not name.isprintable() or name.casefold() in existing:
            QMessageBox.warning(self, "Имя профиля", "Введите уникальное имя длиной от 1 до 40 символов.")
            return
        self.enroll(identifier=uuid4().hex, name=name)

    def enroll(self, extend=False, *, identifier=None, name=None):
        if self.dialog_open or self.job or QApplication.activeModalWidget():
            return
        if not model_ready(self.config.model):
            self.download()
            return
        config = replace(self.config, voice_profile=self.config.voice_profile if identifier is None else identifier)

        def activate():
            self.config.voice_profile = config.voice_profile
            self.save_settings()

        self.bring_to_front()
        self.open_audio_dialog(lambda: EnrollmentDialog(config, extend, self, name=name), activate)

    def remove_profile(self):
        if self.dialog_open or self.job or QApplication.activeModalWidget():
            return
        self.bring_to_front()
        name = self.profiles.get(self.config.voice_profile)
        if name is None:
            return
        answer = QMessageBox.question(self, "Удалить голосовой профиль", f"Удалить профиль «{name}» и его сохранённые голосовые образцы?")
        if answer == QMessageBox.StandardButton.Yes:
            try:
                self.set_filter(False)
                profile_path(self.config.model, self.config.voice_profile).unlink(missing_ok=True)
                self.config.voice_profile = ""
                self.save_settings()
            except OSError as exc:
                self.status_override = str(exc)
            self.profile_status()

    def open_test(self):
        self.bring_to_front()
        effect, pitch, strength = self.voice_controls()
        self.open_audio_dialog(lambda: TestDialog(replace(self.config, effect=effect, pitch_shift=pitch, effect_strength=strength), self))

    def open_audio_dialog(self, create, on_accept=None):
        if self.dialog_open or self.job is not None:
            return
        self.dialog_open = True
        self.engine.set_mode(False, True, False)
        self.engine.stop()
        self.setEnabled(False)

        def after_stop():
            if self.engine.busy:
                QTimer.singleShot(80, after_stop)
                return
            self.setEnabled(True)
            try:
                window = create()
                result = window.exec()
                if result == QDialog.DialogCode.Accepted and on_accept:
                    on_accept()
                if isinstance(window, TestDialog) and window.cable_ms is not None:
                    self.cable_ms = window.cable_ms
                window.deleteLater()
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Микрофон", str(exc))
            finally:
                self.dialog_open = False
                self.profile_status()
                self.apply_mode()

        after_stop()

    def download(self):
        if self.job:
            return
        if model_ready(self.config.model):
            self.status_override = ""
            QMessageBox.information(self, "Нейросеть", f"Модель {self.config.model} уже доступна для автономной работы.")
            return
        if self.config.model == "wesep":
            self.status_override = "WeSep отсутствует. Используйте установщик или выполните prepare-wesep.ps1 из исходников."
            return
        answer = QMessageBox.question(self, "Загрузить модели", "Загрузить веса Scicom Voice Isolator, Silero VAD и pyannote с сайтов разработчиков? Для Scicom опубликована пометка лицензии other. Голос и профиль хранятся локально.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.status_override = "Загрузка нейросетей…"
        precision = self.config.model
        self.job = Job(lambda report: download_models(precision, report=report))
        self.job.signals.progress.connect(self.download_progress)
        self.job.signals.error.connect(self.download_failed)
        self.job.signals.done.connect(self.download_done)
        QThreadPool.globalInstance().start(self.job)

    def download_progress(self, text):
        self.status_override = text

    def download_failed(self, text):
        self.job = None
        self.status_override = f"Загрузка прервана. {text}"

    def download_done(self, _):
        self.job = None
        self.status_override = ""
        self.profile_status()
        QMessageBox.information(self, "Нейросеть", "Модель готова. Теперь можно зарегистрировать голос или включить фильтрацию.")

    def open_log(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Журнал приложения")
        dialog.resize(710, 440)
        layout = QVBoxLayout(dialog)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        try:
            view.setPlainText((DATA / "application.log").read_text(encoding="utf-8", errors="replace")[-100000:])
        except OSError as exc:
            view.setPlainText(str(exc))
        layout.addWidget(view)
        self.button(layout, "Закрыть", dialog.accept)
        dialog.exec()

    def nativeEvent(self, event_type, message):
        if sys.platform == "win32" and hasattr(self, "engine"):
            from ctypes.wintypes import MSG

            msg = MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and self.hotkeys and msg.wParam in self.hotkeys.ids:
                if not self.closing and not self.dialog_open and QApplication.activeModalWidget() is None:
                    action = self.hotkeys.ids[msg.wParam]
                    if action == "filter":
                        self.toggle_filter()
                    elif action == "overlay":
                        self.toggle_sound_overlay()
                    elif action == "next":
                        self.cycle_effect()
                    else:
                        self.set_effect(action)
                return True, 0
            if msg.message == 0x0219 and msg.wParam in (0x0007, 0x8000, 0x8004):
                QTimer.singleShot(400, self.audio_devices_changed)
            elif msg.message == 0x0218 and msg.wParam in (0x0007, 0x0012):
                QTimer.singleShot(400, self.ask_refresh)
        return super().nativeEvent(event_type, message)

    def closeEvent(self, event):
        if self.closing:
            event.accept()
        elif self.tray.isVisible():
            self.engine.set_monitor(None)
            self.hide()
            event.ignore()
        else:
            self.quit()
            event.accept()

    def quit(self):
        if self.job or self.dialog_open:
            self.bring_to_front()
            return
        self.closing = True
        self.sound_overlay.close()
        if self.slider_save.isActive():
            self.save_settings()
        if self.hotkeys:
            self.hotkeys.close()
        self.engine.set_mode(False, True, False)
        self.engine.stop(wait=True)
        self.tray.hide()
        self.gpu.close()
        QApplication.instance().quit()


def main(argv=None):
    parser = argparse.ArgumentParser(prog=APP_NAME)
    parser.add_argument("--autostart", action="store_true")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--runtime-check", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        set_taskbar_identity()
    app = QApplication([APP_NAME])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setWindowIcon(microphone_icon())
    app.setQuitOnLastWindowClosed(False)
    if sys.platform != "win32":
        QMessageBox.critical(None, APP_NAME, "Требуется Windows 10 или 11")
        return 1
    info = None
    if args.runtime_check:
        import numpy as np
        import onnxruntime as ort
        from .models import Enrollment, create_separator

        found, _, _ = devices()
        encoder = Enrollment(MODEL_DIR, "wesep")
        sample = np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32)
        vector = encoder.embed(sample)
        separator = create_separator(Settings(compute="CPU"), vector[None])
        for start in range(0, 6400, 320):
            sound, _, _ = separator.process(sample[start:start + 320])
            if sound.shape != (320,) or not np.all(np.isfinite(sound)):
                raise RuntimeError("Некорректный выход упакованной модели")
        info = {"version": __version__, "providers": ort.get_available_providers(), "devices": len(found), "embedding": len(vector)}
    configure_logging()
    lock = QLockFile(str(DATA / "application.lock"))
    lock.setStaleLockTime(0)
    suffix = hashlib.blake2s(str(DATA).encode(), digest_size=8).hexdigest()
    server_name = f"PersonalVoiceMicrophone-{suffix}"
    if not lock.tryLock(0):
        socket = QLocalSocket()
        socket.connectToServer(server_name)
        socket.waitForConnected(700)
        return 0
    from ctypes.wintypes import BOOL, HANDLE, LPCWSTR, LPVOID

    create_mutex = ctypes.windll.kernel32.CreateMutexW
    create_mutex.argtypes = (LPVOID, BOOL, LPCWSTR)
    create_mutex.restype = HANDLE
    installer_mutex = create_mutex(None, False, "PersonalVoiceMicrophone.Install.4B596A6F")
    if not installer_mutex:
        LOG.warning("Не удалось зарегистрировать запущенное приложение для установщика")
    server = QLocalServer()
    QLocalServer.removeServer(server_name)
    if not server.listen(server_name):
        LOG.warning("Локальный сервер недоступен: %s", server.errorString())
    config = Settings.load()
    apply_theme(app, config.theme)
    window = Window(config, enable_hotkeys=not args.runtime_check)

    def handle_instance():
        socket = server.nextPendingConnection()
        if socket:
            socket.disconnectFromServer()
            socket.deleteLater()
        window.bring_to_front()

    server.newConnection.connect(handle_instance)
    if args.runtime_check:
        args.runtime_check.write_text(json.dumps(info, indent=2), encoding="utf-8")
        QTimer.singleShot(0, window.quit)
    elif not (args.autostart and config.start_tray and window.tray.isVisible()):
        window.show()
    restart_enabled = config.auto_filter or (config.remember and config.last_enabled)
    if restart_enabled and not args.runtime_check:
        QTimer.singleShot(0, lambda: window.set_filter(True))
    elif window.output_without_filter() and not args.runtime_check:
        QTimer.singleShot(0, window.apply_mode)
    try:
        return app.exec()
    finally:
        if installer_mutex:
            close_handle = ctypes.windll.kernel32.CloseHandle
            close_handle.argtypes = (HANDLE,)
            close_handle(installer_mutex)
