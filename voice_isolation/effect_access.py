import ctypes
import hashlib
import hmac
import json
import logging
import re
import secrets
import sys
from ctypes.wintypes import BOOL, DWORD, HLOCAL, LPCWSTR
from pathlib import Path

from .settings import atomic_json

LOG = logging.getLogger(__name__)
VERIFIER_NAME = "effects-verifier.txt"
VERIFIER_FORMAT = re.compile(r"[0-9a-f]{96}")


def code_digest(code, salt):
    normalized = "".join(code.split()).replace("-", "").upper()
    return hashlib.scrypt(normalized.encode("utf-8"), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2, dklen=32)


def create_code():
    raw = secrets.token_hex(16).upper()
    code = "-".join(raw[index:index + 4] for index in range(0, len(raw), 4))
    salt = secrets.token_bytes(16)
    return code, (salt + code_digest(code, salt)).hex()


class DataBlob(ctypes.Structure):
    _fields_ = [("size", DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def protect_for_windows_user(value, *, decrypt=False):
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    buffer = (ctypes.c_ubyte * len(value)).from_buffer_copy(value)
    source = DataBlob(len(buffer), buffer)
    result = DataBlob()
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    description = ctypes.c_void_p if decrypt else LPCWSTR
    operation.argtypes = (ctypes.POINTER(DataBlob), description, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, DWORD, ctypes.POINTER(DataBlob))
    operation.restype = BOOL
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        release = ctypes.windll.kernel32.LocalFree
        release.argtypes = (HLOCAL,)
        release.restype = HLOCAL
        release(result.data)


class EffectAccess:
    def __init__(self, path, verifier):
        self.path = path
        self.verifier = bytes.fromhex(verifier) if VERIFIER_FORMAT.fullmatch(verifier) else b""

    @classmethod
    def load(cls, folder):
        bundle = getattr(sys, "_MEIPASS", None)
        path = (Path(bundle) if bundle else folder) / VERIFIER_NAME
        try:
            verifier = path.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            verifier = ""
        except (OSError, UnicodeError):
            LOG.exception("Не удалось прочитать данные для активации эффектов")
            verifier = ""
        return cls(folder / "effects-activation.json", verifier)

    def is_active(self):
        if not self.verifier:
            return False
        try:
            encoded = json.loads(self.path.read_text(encoding="ascii"))
            code = protect_for_windows_user(bytes.fromhex(encoded), decrypt=True).decode("utf-8")
            return self.matches(code)
        except FileNotFoundError:
            return False
        except (OSError, TypeError, ValueError):
            LOG.warning("Не удалось восстановить активацию эффектов", exc_info=True)
            return False

    def matches(self, code):
        return bool(self.verifier) and len(code) <= 80 and hmac.compare_digest(
            code_digest(code, self.verifier[:16]), self.verifier[16:],
        )

    def activate(self, code):
        if not self.matches(code):
            return False
        atomic_json(self.path, protect_for_windows_user(code.encode("utf-8")).hex())
        return True
