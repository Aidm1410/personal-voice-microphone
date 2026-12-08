import argparse
import sys
from pathlib import Path
from types import ModuleType

import torch
import yaml
from torch import nn


class Speaker(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, features):
        result = self.encoder(features)
        return result[-1] if isinstance(result, tuple) else result


class SpectralSeparator(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.bands = original.band_width
        self.features = original.BN
        self.separator = original.separator
        self.masks = original.mask

    def forward(self, spectrum, embedding):
        time = spectrum.shape[-1]
        bands = spectrum.split(self.bands, dim=2)
        features = torch.stack([layer(part.reshape(1, -1, time)) for part, layer in zip(bands, self.features)], 1)
        separated = self.separator(features, embedding[:, None, :, None])
        re, im = [], []
        for i, (band, mask) in enumerate(zip(bands, self.masks)):
            raw = mask(separated[:, i]).reshape(1, 2, 2, self.bands[i], time)
            mask_re, mask_im = (raw[:, 0] * raw[:, 1].sigmoid()).unbind(1)
            real, imag = band.unbind(1)
            re.append(real * mask_re - imag * mask_im)
            im.append(real * mask_im + imag * mask_re)
        return torch.stack((torch.cat(re, dim=1), torch.cat(im, dim=1)), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--wesep", type=Path, required=True)
    parser.add_argument("--wespeaker", type=Path, required=True)
    args = parser.parse_args()
    for name, root in (("wesep", args.wesep), ("wespeaker", args.wespeaker)):
        for suffix in ("", ".models"):
            module = ModuleType(name + suffix)
            module.__path__ = [str(root.resolve() / name / suffix.lstrip("."))]
            sys.modules[module.__name__] = module
    from wesep.models.bsrnn import BSRNN

    torch.set_num_threads(2)
    checkpoint = torch.load(args.weights / "avg_model.pt", map_location="cpu", weights_only=True)
    config = yaml.safe_load((args.weights / "config.yaml").read_text(encoding="utf-8"))["model_args"]["tse_model"]
    config["spk_model_init"] = None
    source = BSRNN(**config).eval()
    source.load_state_dict(checkpoint["models"][0], strict=True)
    del checkpoint
    args.destination.mkdir(parents=True, exist_ok=True)
    features = torch.randn(1, 200, 80)
    samples = torch.randn(1, 8192) * 0.05
    with torch.inference_mode():
        speaker = Speaker(source.spk_model).eval()
        spectral = SpectralSeparator(source).eval()
        embedding = speaker(features)
        spectrum = torch.stft(samples, 512, 128, window=torch.hann_window(512), return_complex=True)
        split = torch.stack((spectrum.real, spectrum.imag), 1)
        output = spectral(split, embedding)
        restored = torch.istft(torch.complex(output[:, 0], output[:, 1]), 512, 128, window=torch.hann_window(512), length=samples.shape[-1])
        torch.testing.assert_close(restored, source(samples, features)[0], atol=1e-5, rtol=1e-4)
        torch.onnx.export(speaker, (features,), args.destination / "wesep-speaker.onnx",
                          input_names=["features"], output_names=["embedding"], dynamic_axes={"features": {1: "frames"}}, opset_version=17, dynamo=False)
        torch.onnx.export(spectral, (split, embedding), args.destination / "wesep-separator.onnx",
                          input_names=["spectrum", "embedding"], output_names=["extracted"],
                          dynamic_axes={"spectrum": {3: "frames"}, "extracted": {3: "frames"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(args.destination / "wesep-separator.onnx", args.destination / "wesep-quant.onnx",
                     op_types_to_quantize=["LSTM", "MatMul"], weight_type=QuantType.QInt8)


if __name__ == "__main__":
    main()
