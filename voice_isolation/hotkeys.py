from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence

from .settings import HOTKEY_ACTIONS


MODIFIERS = (
    (Qt.KeyboardModifier.AltModifier, 0x0001),
    (Qt.KeyboardModifier.ControlModifier, 0x0002),
    (Qt.KeyboardModifier.ShiftModifier, 0x0004),
    (Qt.KeyboardModifier.MetaModifier, 0x0008),
)
SPECIAL_KEYS = {
    Qt.Key.Key_Backspace: 0x08, Qt.Key.Key_Tab: 0x09, Qt.Key.Key_Return: 0x0D,
    Qt.Key.Key_Escape: 0x1B, Qt.Key.Key_Space: 0x20, Qt.Key.Key_PageUp: 0x21,
    Qt.Key.Key_PageDown: 0x22, Qt.Key.Key_End: 0x23, Qt.Key.Key_Home: 0x24,
    Qt.Key.Key_Left: 0x25, Qt.Key.Key_Up: 0x26, Qt.Key.Key_Right: 0x27, Qt.Key.Key_Down: 0x28,
    Qt.Key.Key_Insert: 0x2D, Qt.Key.Key_Delete: 0x2E,
    Qt.Key.Key_Semicolon: 0xBA, Qt.Key.Key_Equal: 0xBB, Qt.Key.Key_Comma: 0xBC,
    Qt.Key.Key_Minus: 0xBD, Qt.Key.Key_Period: 0xBE, Qt.Key.Key_Slash: 0xBF,
    Qt.Key.Key_QuoteLeft: 0xC0, Qt.Key.Key_BracketLeft: 0xDB, Qt.Key.Key_Backslash: 0xDC,
    Qt.Key.Key_BracketRight: 0xDD, Qt.Key.Key_Apostrophe: 0xDE,
}


def windows_shortcut(text):
    sequence = QKeySequence.fromString(text, QKeySequence.SequenceFormat.PortableText)
    if sequence.count() != 1:
        raise ValueError("Нужно одно сочетание клавиш")
    combination = sequence[0]
    key = combination.key()
    modifiers = combination.keyboardModifiers()
    native_modifiers = 0x4000 | sum(flag for modifier, flag in MODIFIERS if modifiers & modifier)
    if key == Qt.Key.Key_F12:
        raise ValueError("Windows резервирует F12")
    if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F24:
        native_key = 0x70 + int(key) - int(Qt.Key.Key_F1)
    elif Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
        native_key = (0x60 if modifiers & Qt.KeyboardModifier.KeypadModifier else 0x30) + int(key) - int(Qt.Key.Key_0)
    elif Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
        native_key = int(key)
    else:
        native_key = SPECIAL_KEYS.get(key)
    if native_key is None:
        raise ValueError("Выберите букву в латинской раскладке, цифру, F-клавишу или клавишу навигации")
    return native_modifiers, native_key


def hotkey_bindings(shortcuts):
    bindings, used = {}, {}
    for action, shortcut in shortcuts.items():
        if not shortcut:
            continue
        try:
            keys = windows_shortcut(shortcut)
        except ValueError as exc:
            raise ValueError(f"{HOTKEY_ACTIONS[action]} · {exc}") from exc
        if keys in used:
            raise ValueError(f"{shortcut} уже назначено на «{HOTKEY_ACTIONS[used[keys]]}»")
        used[keys] = action
        bindings[action] = keys
    return bindings
