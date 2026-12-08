import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
ACCENT = "#8ae5a6"


class OverlayIcon(QWidget):
    def __init__(self, symbol):
        super().__init__()
        self.symbol = symbol
        self.setProperty("overlayIcon", True)
        self.setFixedSize(13, 13)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.palette().color(self.foregroundRole()), 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if self.symbol == "losses":
            outline = QPainterPath()
            outline.moveTo(6.5, 1.5)
            outline.lineTo(12, 11)
            outline.lineTo(1, 11)
            outline.closeSubpath()
            painter.drawPath(outline)
            painter.drawLine(6, 5, 6, 7)
            painter.drawPoint(6, 9)
        elif self.symbol == "attenuation":
            painter.drawLine(2, 2, 2, 11)
            painter.drawLine(6, 5, 6, 11)
            painter.drawLine(10, 8, 10, 11)
        elif self.symbol == "delay":
            painter.drawEllipse(QRectF(1, 1, 11, 11))
            painter.drawLine(6, 3, 6, 7)
            painter.drawLine(6, 7, 9, 7)
        else:
            painter.drawEllipse(QRectF(4, 1, 5, 5))
            painter.drawArc(QRectF(2, 7, 9, 8), 0, 180 * 16)
        painter.end()


def microphone_pixmap(size, color, muted):
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 64, size / 64)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#15251f"))
    painter.drawRoundedRect(QRectF(1, 1, 62, 62), 17, 17)

    painter.setBrush(QColor("#eaf8ef") if muted else QColor(color))
    painter.drawRoundedRect(QRectF(25, 12, 14, 25), 7, 7)
    pen = QPen(QColor(color), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(QRectF(19, 20, 26, 25), 180 * 16, 180 * 16)
    painter.drawLine(32, 46, 32, 52)
    painter.drawLine(26, 52, 38, 52)
    if muted:
        painter.setPen(QPen(QColor("#15251f"), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(16, 15, 48, 48)
        painter.setPen(pen)
        painter.drawLine(16, 15, 48, 48)
    else:
        painter.drawLine(11, 28, 11, 35)
        painter.drawLine(53, 28, 53, 35)
    painter.end()
    return pixmap


def microphone_icon(color=ACCENT, *, muted=False):
    result = QIcon()
    for size in SIZES[:-2]:
        result.addPixmap(microphone_pixmap(size, color, muted))
    return result


def write_icon(path):
    entries, images = [], []
    offset = 6 + 16 * len(SIZES)
    for size in SIZES:
        data = QByteArray()
        stream = QBuffer(data)
        stream.open(QIODevice.OpenModeFlag.WriteOnly)
        if not microphone_pixmap(size, ACCENT, False).save(stream, "PNG"):
            raise RuntimeError("Не удалось создать значок приложения")
        stream.close()
        images.append(bytes(data))
        entries.append(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    Path(path).write_bytes(struct.pack("<HHH", 0, 1, len(entries)) + b"".join(entries + images))


if __name__ == "__main__":
    app = QApplication([sys.argv[0], "-platform", "offscreen"])
    write_icon(sys.argv[1])
