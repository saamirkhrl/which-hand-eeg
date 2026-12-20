"""Write a contract-conformant MOCK trial pack (not real data) for testing the web demo.
Usage: python make_mock_pack.py <out_data_dir> [--channels 64|21]   (never point this at web/data/)
Needs numpy, onnx, onnxruntime."""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

out = Path(sys.argv[1])
NCH = int(sys.argv[sys.argv.index("--channels") + 1]) if "--channels" in sys.argv else 64
assert NCH in (64, 21)
if out.resolve().name == "data" and out.resolve().parent.name == "web":
    sys.exit("refusing to write into the real web/data")
(out / "maps").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
N, C, T = 42, NCH, 480
STRIP = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
ch = STRIP + (["Pz"] + [f"X{i}" for i in range(C - 22)] if C == 64 else [])
disp = ["FC3", "C3", "CP3", "Cz", "FC4", "C4", "CP4", "Pz" if C == 64 else "CPz"]

t = np.arange(T) / 160
x = rng.standard_normal((N, C, T)).astype(np.float32) * 0.5
x += (np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (N, C, 1))) * 0.8).astype(np.float32)
x.astype("<f4").tofile(out / "trials.bin")

# tiny ONNX: ReduceMean over time -> Reshape [n,64] -> Gemm to 2 logits
W = (rng.standard_normal((C, 2)) * 3).astype(np.float32)
b = np.zeros(2, np.float32)
inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 1, C, 480])
outp = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 2])
nodes = [
    helper.make_node("ReduceMean", ["x"], ["m"], axes=[3], keepdims=0),
    helper.make_node("Reshape", ["m", "shp"], ["m2"]),
    helper.make_node("Gemm", ["m2", "W", "b"], ["logits"]),
]
g = helper.make_graph(nodes, "mock", [inp], [outp], [
    numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b"),
    numpy_helper.from_array(np.array([-1, C], np.int64), "shp")])
model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, out / "model.onnx")

sess = ort.InferenceSession(str(out / "model.onnx"))
subjects = rng.permutation(np.arange(1, 22)).tolist()
trials = []
for i in range(N):
    l = sess.run(None, {"x": x[i:i + 1, None]})[0][0].astype(np.float64)
    p = np.exp(l - l.max()); p /= p.sum()
    label = int(rng.integers(0, 2))
    pred = int(p[1] > p[0])
    trials.append(dict(i=i, subject=subjects[i // 2], run=int(rng.choice([4, 8, 12])), onset_s=0.0, label=label,
                       label_name=["left", "right"][label], probs=[round(float(p[0]), 6), round(float(p[1]), 6)],
                       pred=pred, correct=pred == label, map=f"maps/trial_{i:02d}.png"))


def png(path, w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


for i in range(N):
    png(out / "maps" / f"trial_{i:02d}.png", 220, 220, (230, 120 + i * 3, 110))
png(out / "erd_mu.png", 300, 300, (150, 180, 230))
png(out / "model_mu.png", 300, 300, (235, 150, 140))

meta = dict(version=1, sfreq=160, n_channels=C, pack_model="full64" if C == 64 else "motor21", n_samples=480, tmin=0.0, ch_names=ch,
            class_names=["left", "right"], display_channels=disp, display_channel_idx=[ch.index(c) for c in disp],
            model=dict(file="model.onnx", input_name="x", output_name="logits", input_shape=[1, 1, C, 480]),
            bin=dict(file="trials.bin", dtype="float32", byteorder="little", shape=[N, C, T]),
            test_summary=dict(accuracy=0.612, ci95=[0.55, 0.67], n_subjects=21, n_trials=1000, csp_lda_accuracy=0.58),
            maps=dict(erd_mu="erd_mu.png", model_mu="model_mu.png"), trials=trials)
(out / "trials.json").write_text(json.dumps(meta))
print("wrote mock pack to", out)
