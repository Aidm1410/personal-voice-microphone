import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .audio import devices
from .diagnostics import evaluate, read_audio
from .models import MODEL_DIR, Enrollment, download_models, load_profile, model_ready
from .settings import PRESETS, Settings


def main(argv=None):
    parser = argparse.ArgumentParser(prog="voice-microphone-tools")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("download", help="Загрузить модели для автономной работы")
    setup.add_argument("--precision", choices=("wesep", "int8", "fp32", "all"), default="int8")
    setup.add_argument("--directory", type=Path, default=MODEL_DIR)
    commands.add_parser("doctor", help="Проверить ОС, устройства и нейросетевой рантайм")
    bench = commands.add_parser("evaluate", help="Оценить качество на выровненных дорожках")
    bench.add_argument("mixture", type=Path)
    bench.add_argument("--owner", type=Path)
    bench.add_argument("--interference", type=Path)
    bench.add_argument("--enrollment", type=Path, action="append", default=[])
    bench.add_argument("--output", type=Path)
    bench.add_argument("--models", type=Path, default=MODEL_DIR)
    bench.add_argument("--preset", choices=PRESETS, default="Сбалансированный")
    bench.add_argument("--precision", choices=("wesep", "int8", "fp32"), default="wesep")
    bench.add_argument("--compute", choices=("Авто", "CPU", "GPU"), default="CPU")
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            options = ("int8", "fp32") if args.precision == "all" else (args.precision,)
            for precision in options:
                download_models(precision, args.directory, print)
        elif args.command == "doctor":
            import onnxruntime as ort
            import psutil

            if sys.platform != "win32" or sys.getwindowsversion().build < 17763 or platform.machine().upper() not in ("AMD64", "X86_64"):
                raise RuntimeError("Требуется Windows 10 1809 или новее, x64")
            found, mic, _ = devices()
            print(platform.platform(), platform.machine(), platform.python_version())
            print(f"RAM: {psutil.virtual_memory().available / 2**30:.1f} GiB; CPU: {psutil.cpu_count()}")
            print("ONNX Runtime:", ", ".join(ort.get_available_providers()))
            print("Модели:", ", ".join(name for name in ("wesep", "int8", "fp32") if model_ready(name)) or "требуется загрузка")
            for device in found:
                print(f"{'*' if device.index == mic else ' '} {device.name} ({device.rate} Гц, входов {device.inputs}, выходов {device.outputs})")
            if not any(item.inputs and item.physical for item in found):
                print("Подключите физический микрофон")
            if not any(item.outputs and item.virtual for item in found):
                print("Установите VB-CABLE")
        else:
            import soundfile as sf

            config = Settings(model=args.precision, compute=args.compute)
            config.use_preset(args.preset)
            if args.enrollment:
                enroll = Enrollment(args.models, args.precision)
                vectors = np.stack([enroll.embed(read_audio(path)) for path in args.enrollment])
            else:
                vectors = load_profile(precision=args.precision)
            result = evaluate(config, vectors, read_audio(args.mixture), read_audio(args.owner) if args.owner else None,
                              read_audio(args.interference) if args.interference else None, args.models)
            if args.output:
                sf.write(args.output, result.filtered, 16000)
            print(json.dumps(result.report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"Ошибка. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
