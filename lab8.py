"""Lab 8: Quantization and export (Tasks 1-5).

NOTE: this uses a stand-in model (a small CNN on FashionMNIST).
If your course already gave you a model/dataset, use those instead.

Run:  python lab8.py
"""
import copy
import gzip
import io
import json
import platform
import random
import time

import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.ao import quantization as tq
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42
EPOCHS = 3


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# ---------- Backend ----------
machine = platform.machine().lower()
BACKEND = "qnnpack" if machine in ("arm64", "aarch64") else "fbgemm"
if (BACKEND == "fbgemm"
        and BACKEND not in torch.backends.quantized.supported_engines
        and "onednn" in torch.backends.quantized.supported_engines):
    print("fbgemm is not available in this PyTorch build; using onednn instead.")
    BACKEND = "onednn"
if BACKEND not in torch.backends.quantized.supported_engines:
    raise SystemExit(f"{BACKEND} not supported here. Available: "
                     f"{torch.backends.quantized.supported_engines}")
torch.backends.quantized.engine = BACKEND
torch.set_num_threads(1)  # steadier latency measurements
set_seed()
print("PyTorch:", torch.__version__, "| CPU:", machine, "| backend:", BACKEND)

# ---------- Data ----------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])
train_set = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST("data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=256)


# ---------- Model ----------
class Net(nn.Module):
    """c1, c2, h control the size: big = baseline, small = student."""

    def __init__(self, c1=16, c2=32, h=128):
        super().__init__()
        self.quant = tq.QuantStub()      # does nothing until static quantization
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c2 * 7 * 7, h)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(h, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.fc2(self.relu3(self.fc1(x)))
        return self.dequant(x)


def train(model, epochs, lr=1e-3, teacher=None, T=4.0, alpha=0.7):
    """Normal training, or distillation if a teacher is given."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            out = model(x)
            loss = F.cross_entropy(out, y)
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(x)
                soft = F.kl_div(F.log_softmax(out / T, dim=1),
                                F.softmax(t_out / T, dim=1),
                                reduction="batchmean") * T * T
                loss = alpha * soft + (1 - alpha) * loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}/{epochs}  loss {total / len(train_loader):.4f}")
    model.eval()
    return model


# ---------- Measurements ----------
@torch.no_grad()
def accuracy(model):
    model.eval()
    correct = sum((model(x).argmax(1) == y).sum().item() for x, y in test_loader)
    return 100 * correct / len(test_set)


def median_ms(run, warmup=30, repeats=500):
    for _ in range(warmup):
        run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def sizes_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    raw = buf.getvalue()
    return len(raw) / 1024, len(gzip.compress(raw)) / 1024


results = {}


@torch.no_grad()
def evaluate(name, model):
    model.eval()
    one = test_set[0][0].unsqueeze(0)  # latency for ONE image
    size, zipped = sizes_kb(model)
    results[name] = {"accuracy": accuracy(model),
                     "latency_ms": median_ms(lambda: model(one)),
                     "size_kb": size, "gzip_kb": zipped}
    print(name, {k: round(v, 3) for k, v in results[name].items()})


# ---------- Train baseline ----------
print("\nTraining baseline...")
baseline = train(Net(), EPOCHS)
torch.save(baseline.state_dict(), "baseline.pt")

# ---------- Task 1: manual quantization ----------
print("\nTask 1: manual quantization of conv2 weights")
W = baseline.conv2.weight.detach().numpy().copy()


def fake_quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1                  # 127, 7, 1
    if per_channel:                             # one scale per output channel
        max_abs = np.abs(w).max(axis=(1, 2, 3), keepdims=True)
    else:                                       # one scale for the whole tensor
        max_abs = np.abs(w).max()
    scale = np.where(max_abs > 0, max_abs / qmax, 1.0)
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)  # float -> int
    restored = q.astype(np.float32) * scale     # int -> float (zero-point = 0)
    return q, restored


manual = []
for bits in (8, 4, 2):
    for per_channel in (False, True):
        q, restored = fake_quantize(W, bits, per_channel)
        mse = float(np.mean((W - restored) ** 2))
        kind = "per-channel" if per_channel else "per-tensor"
        manual.append({"bits": bits, "type": kind, "mse": mse})
        print(f"  {bits}-bit {kind:11s}  MSE = {mse:.4e}  "
              f"integer range [{q.min()}, {q.max()}]")

# ---------- Baseline, pruned, distilled ----------
print()
evaluate("baseline", baseline)

print("\nPruning 50% of weights, then fine-tuning...")
pruned = copy.deepcopy(baseline)
layers = [(m, "weight") for m in (pruned.conv1, pruned.conv2, pruned.fc1, pruned.fc2)]
prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=0.5)
train(pruned, 1, lr=3e-4)
for module, param in layers:
    prune.remove(module, param)  # make the zeros permanent
zeros = sum((m.weight == 0).sum().item() for m, _ in layers)
total = sum(m.weight.numel() for m, _ in layers)
print(f"  sparsity: {100 * zeros / total:.1f}%")
evaluate("pruned", pruned)

print("\nTraining distilled student (teacher = baseline)...")
student = train(Net(8, 16, 64), EPOCHS, teacher=baseline)
evaluate("distilled", student)

# ---------- Task 2: dynamic quantization ----------
print("\nTask 2: dynamic quantization (Linear layers only)")
dynamic = tq.quantize_dynamic(copy.deepcopy(baseline), {nn.Linear}, dtype=torch.qint8)
evaluate("dynamic_quant", dynamic)

# ---------- Task 3: static quantization ----------
print("\nTask 3: static quantization")
calib_ids = random.Random(SEED).sample(range(len(train_set)), 500)
calib_loader = DataLoader(Subset(train_set, calib_ids), batch_size=50)
counts = np.bincount(train_set.targets[calib_ids].numpy(), minlength=10)
print("  calibration images per class:", counts.tolist())


def static_quantize(float_model):
    m = copy.deepcopy(float_model).eval()
    tq.fuse_modules(m, [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]],
                    inplace=True)
    m.qconfig = tq.get_default_qconfig(BACKEND)
    tq.prepare(m, inplace=True)          # add observers
    with torch.no_grad():
        for x, _ in calib_loader:        # calibration: observe value ranges
            m(x)
    tq.convert(m, inplace=True)          # convert to int8
    return m


evaluate("static_quant", static_quantize(baseline))

# ---------- Task 5: combinations (static quantization) ----------
print("\nTask 5: combined variants")
evaluate("pruned+quant", static_quantize(pruned))
evaluate("distilled+quant", static_quantize(student))

# ---------- Task 4: ONNX ----------
print("\nTask 4: ONNX export and check")
example = torch.stack([test_set[0][0], test_set[1][0]])
torch.onnx.export(baseline, (example,), "baseline.onnx",
                  input_names=["input"], output_names=["logits"],
                  dynamo=True, external_data=False,
                  dynamic_shapes=({0: torch.export.Dim("batch")},))

options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession("baseline.onnx", sess_options=options,
                               providers=["CPUExecutionProvider"])

max_diff = 0.0
with torch.no_grad():
    for x, _ in test_loader:             # check ALL test images
        torch_out = baseline(x).numpy()
        onnx_out = session.run(None, {"input": x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(torch_out - onnx_out).max()))

one_np = test_set[0][0].unsqueeze(0).numpy()
onnx_result = {"max_abs_diff": max_diff, "passed": max_diff <= 1e-4,
               "latency_ms": median_ms(lambda: session.run(None, {"input": one_np}))}
print(" ", onnx_result)

# ---------- Table, plot, metrics ----------
header = "| Variant | Accuracy (%) | Latency (ms) | Size (KB) | Gzip size (KB) |"
rows = [header, "|---|---|---|---|---|"]
order = ["baseline", "pruned", "distilled", "dynamic_quant",
         "static_quant", "pruned+quant", "distilled+quant"]
for name in order:
    r = results[name]
    rows.append(f"| {name} | {r['accuracy']:.2f} | {r['latency_ms']:.3f} | "
                f"{r['size_kb']:.1f} | {r['gzip_kb']:.1f} |")
table = "\n".join(rows)
print("\n" + table)
with open("results_table.md", "w") as f:
    f.write(table + "\n")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, key, label in zip(axes, ("latency_ms", "size_kb"),
                          ("Latency (ms, 1 image)", "Size (KB)")):
    for number, name in enumerate(order, 1):
        r = results[name]
        ax.scatter(r[key], r["accuracy"], marker=f"${number}$", s=150,
                   label=f"{number}: {name}")
    ax.set_xlabel(label)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Accuracy vs {label}")
    ax.grid(alpha=0.3)
axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout()
fig.savefig("tradeoffs.png", dpi=150, bbox_inches="tight")

with open("metrics.json", "w") as f:
    json.dump({"seed": SEED, "backend": BACKEND, "torch": torch.__version__,
               "cpu": machine, "variants": results,
               "manual_quantization": manual, "onnx": onnx_result}, f, indent=2)
print("\nDone: results_table.md, tradeoffs.png, metrics.json, baseline.pt, baseline.onnx")