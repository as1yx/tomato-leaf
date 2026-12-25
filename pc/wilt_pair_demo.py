"""Run one cropped leaf through two KModels on PC. No device connection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def score(stage):
    import numpy as np
    import nncase

    name, folder = {
        1: ("tomato.kmodel", "results/lamp/quantized"),
        2: ("symptoms.kmodel", "results/wilt/uint8"),
    }[stage]
    directory = HERE / f"stage{stage}"
    if not directory.exists():
        directory = ROOT / folder
    model = (directory / name).read_bytes()
    meta = json.loads((directory / "model.json").read_text(encoding="utf8"))
    if hashlib.sha256(model).hexdigest() != meta["kmodel_sha256"]:
        raise ValueError(f"Unexpected model digest for {name}")
    pixels = np.frombuffer(sys.stdin.buffer.read(), dtype=np.uint8).copy()
    pixels = pixels.reshape(meta["input_shape"])
    sim = nncase.Simulator()
    sim.load_model(model)
    tensor = nncase.RuntimeTensor.from_numpy(pixels)
    sim.set_input_tensor(0, tensor)
    sim.run()
    a, b = map(float, sim.get_output_tensor(0).to_numpy().copy().ravel())
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("Invalid logits")
    m = max(a, b)
    p = math.exp(b - m) / (math.exp(a - m) + math.exp(b - m))
    print(json.dumps([p, meta["threshold"]]), flush=True)


def classify(path):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w = min(im.size)
    x, y = (im.width - w) // 2, (im.height - w) // 2
    frame = np.asarray(im.crop((x, y, x + w, y + w)))
    pixels = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
    frozen = pixels.transpose(2, 0, 1).tobytes()

    def run(stage):
        with tempfile.TemporaryDirectory() as workspace:
            # Each child exits, releasing the model, before the next stage starts.
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--stage", str(stage)],
                input=frozen, stdout=subprocess.PIPE, check=True, cwd=workspace)
            return json.loads(proc.stdout.splitlines()[-1])

    gate, threshold = run(1)
    result = dict(p_unhealthy=gate, stage2=False, p_lesion=None, prediction="healthy")
    if gate >= threshold:
        lesion, cutoff = run(2)
        result.update(stage2=True, p_lesion=lesion,
                      prediction="lesion" if lesion >= cutoff else "wilt")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?")
    parser.add_argument("--stage", choices=(1, 2), type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        score(args.stage)
    elif args.image:
        # Prefer the existing local project runtime when present.
        dotnet = ROOT / "data/compiler/dotnet7"
        packages = Path(sys.prefix) / "Lib/site-packages"
        if dotnet.is_dir():
            os.environ["DOTNET_ROOT"] = str(dotnet)
        if (packages / "nncase/modules/kpu").is_dir():
            os.environ["NNCASE_PLUGIN_PATH"] = str(packages / "nncase/modules/kpu")
            os.environ["PATH"] = str(packages) + os.pathsep + os.environ.get("PATH", "")
        print(json.dumps(classify(args.image), indent=2))
    else:
        parser.error("Please specify an image path.")
