import argparse
import importlib.util
import io
import json
import os


def load_synth(path):
    spec = importlib.util.spec_from_file_location("synth", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def png(array):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", required=True)
    a = ap.parse_args()
    synth = load_synth(a.synth)
    reference = json.load(open(a.reference))
    folder = os.path.splitext(a.out)[0]
    os.makedirs(folder, exist_ok=True)
    fixtures = []
    for ref in reference:
        case = synth.make_case(ref["case"])
        frames = []
        for k, frame in enumerate(case["frames"]):
            name = f"{case['page']}-{case['size'][0]}x{case['size'][1]}-{k}.png"
            with open(os.path.join(folder, name), "wb") as f:
                f.write(png(frame))
            frames.append(f"{os.path.basename(folder)}/{name}")
        fixtures.append(dict(
            name=f"{ref['page']}-{ref['case']}",
            task=case["task"],
            frames=frames,
            states=[[round(float(v), 6) for v in row] for row in case["states"]],
            times=[round(float(t), 6) for t in case["times"]],
            pointer_px=ref["pointer_px"],
            gesture=ref["gesture"],
            status=ref["status"],
        ))
    about = dict(
        model="ai-ecoverse/Dexter-1-0.8B-ONNX",
        revision=a.revision,
        reference="the authors' PyTorch code in fp32 on the CPU, from the models recipe dexter-1-0.8b",
        generator="scripts/dexter-fixtures.py",
    )
    with open(a.out, "w") as f:
        json.dump(dict(about, fixtures=fixtures), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
