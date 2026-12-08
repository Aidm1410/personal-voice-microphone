import ctypes
import logging
import os
import subprocess
import sys
from pathlib import Path
from ctypes.wintypes import BOOL, DWORD, HANDLE, HWND, UINT

from .settings import APP_NAME, APP_USER_MODEL_ID

LOG = logging.getLogger(__name__)
DRIVER_URL = "https://vb-audio.com/Cable/"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "PersonalVoiceMicrophone"
WM_HOTKEY = 0x0312


def autostart_enabled():
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            return bool(winreg.QueryValueEx(key, RUN_VALUE)[0])
    except FileNotFoundError:
        return False


def set_autostart(enabled):
    import winreg

    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, access=winreg.KEY_SET_VALUE) as key:
        if enabled:
            executable = Path(sys.executable)
            if getattr(sys, "frozen", False):
                args = [str(executable)]
            else:
                pythonw = executable.with_name("pythonw.exe")
                args = [str(pythonw if pythonw.exists() else executable), "-m", "voice_isolation"]
            command = subprocess.list2cmdline([*args, "--autostart"])
            winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, command)
        elif autostart_enabled():
            winreg.DeleteValue(key, RUN_VALUE)


def sound_settings():
    subprocess.Popen(["control.exe", "mmsys.cpl,,1"], creationflags=subprocess.CREATE_NO_WINDOW)


def set_taskbar_identity():
    set_app_id = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
    set_app_id.argtypes = (ctypes.c_wchar_p,)
    set_app_id.restype = ctypes.c_long
    result = set_app_id(APP_USER_MODEL_ID)
    if result < 0:
        LOG.warning("Не удалось настроить значок на панели задач: HRESULT 0x%08x", result & 0xFFFFFFFF)


class EffectHotkeys:
    def __init__(self):
        self.handle = None
        self.ids = {}
        self.bindings = {}
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.register = user32.RegisterHotKey
        self.register.argtypes = (HWND, ctypes.c_int, UINT, UINT)
        self.register.restype = BOOL
        self.unregister = user32.UnregisterHotKey
        self.unregister.argtypes = (HWND, ctypes.c_int)
        self.unregister.restype = BOOL

    def configure(self, handle, bindings):
        if self.handle == handle and self.bindings == bindings:
            return set()
        self.close()
        self.handle = handle
        failed = set()
        for identifier, (action, (modifiers, key)) in enumerate(bindings.items(), 1):
            if self.register(handle, identifier, modifiers, key):
                self.ids[identifier] = action
                self.bindings[action] = (modifiers, key)
            else:
                failed.add(action)
                LOG.warning("Не удалось зарегистрировать горячую клавишу %s: Win32 %s", action, ctypes.get_last_error())
        return failed

    def occupied(self, handle, bindings):
        owned = set(self.bindings.values()) if self.handle == handle else set()
        candidates = [(action, keys) for action, keys in bindings.items() if keys not in owned]
        for identifier, (action, (modifiers, key)) in enumerate(candidates, 0x6000):
            if not self.register(handle, identifier, modifiers, key):
                return action
            if not self.unregister(handle, identifier):
                LOG.warning("Не удалось освободить проверочную горячую клавишу: Win32 %s", ctypes.get_last_error())
                return action
        return None

    def close(self):
        for identifier in self.ids:
            if not self.unregister(self.handle, identifier):
                LOG.warning("Не удалось снять горячую клавишу %s: Win32 %s", identifier, ctypes.get_last_error())
        self.ids.clear()
        self.bindings.clear()
        self.handle = None


class GpuCounterValue(ctypes.Structure):
    _fields_ = [("status", DWORD), ("value", ctypes.c_double)]


class GpuCounterItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("sample", GpuCounterValue)]


class GpuStats:
    def __init__(self):
        self.query = HANDLE()
        self.counter = HANDLE()
        self.prefix = f"pid_{os.getpid()}_"
        try:
            self.api = ctypes.WinDLL("pdh")
            self.api.PdhOpenQueryW.argtypes = (ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(HANDLE))
            self.api.PdhAddEnglishCounterW.argtypes = (HANDLE, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(HANDLE))
            self.api.PdhCollectQueryData.argtypes = (HANDLE,)
            self.api.PdhCloseQuery.argtypes = (HANDLE,)
            self.api.PdhGetFormattedCounterArrayW.argtypes = (
                HANDLE, DWORD, ctypes.POINTER(DWORD), ctypes.POINTER(DWORD), ctypes.c_void_p,
            )
            if self.api.PdhOpenQueryW(None, 0, ctypes.byref(self.query)):
                return
            code = self.api.PdhAddEnglishCounterW(
                self.query, r"\GPU Engine(*)\Utilization Percentage", 0, ctypes.byref(self.counter),
            )
            if code:
                LOG.info("Счётчики GPU недоступны: 0x%08x", code & 0xFFFFFFFF)
                self.close()
            else:
                self.api.PdhCollectQueryData(self.query)
        except (AttributeError, OSError) as exc:
            LOG.info("Счётчики GPU недоступны: %s", exc)

    def utilization(self):
        if not self.counter or self.api.PdhCollectQueryData(self.query):
            return "—"
        size, count = DWORD(), DWORD()
        read = self.api.PdhGetFormattedCounterArrayW
        fmt = 0x200  # PDH_FMT_DOUBLE
        status = read(self.counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if (status & 0xFFFFFFFF) != 0x800007D2 or not size.value:
            return "—"
        buffer = ctypes.create_string_buffer(size.value)
        status = read(self.counter, fmt, ctypes.byref(size), ctypes.byref(count), buffer)
        if (status & 0xFFFFFFFF) == 0x800007D2 and size.value:
            buffer = ctypes.create_string_buffer(size.value)
            status = read(self.counter, fmt, ctypes.byref(size), ctypes.byref(count), buffer)
        if status:
            return "—"
        items = ctypes.cast(buffer, ctypes.POINTER(GpuCounterItem))
        values = (
            item.sample.value for item in items[:count.value]
            if item.name and item.name.startswith(self.prefix) and item.sample.status in (0, 1)
        )
        # The busiest engine represents the process without adding percentages from unrelated engines.
        value = min(100.0, max(0.0, max(values, default=0.0)))
        return f"{value:.1f}%"

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = HANDLE()
            self.counter = HANDLE()


def driver_error():
    return f"Установите VB-CABLE и переименуйте устройство записи CABLE Output в {APP_NAME}."
