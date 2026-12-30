import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
import torchvision.models as tv_models

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
SPLITS_DIR = DATASET / "splits_10cls"
PRETRAINED_NPU = ROOT / "raw_sources" / "M-CNN-NPU" / "model" / "role56" / "integer_model.npz"
OUT_DIR = ROOT / "model" / "cnn10_int8_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = SPLITS_DIR / "cached_56x56_rgb565.npz"

IMG_SIZE = 56
NUM_CLASSES = 10


def to_rgb565_56(path: Path) -> np.ndarray:
    """Resize preserving aspect ratio onto 56x56 white canvas and pack as uint16 RGB565."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = (IMG_SIZE - 4) / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
        canvas.paste(resized, ((IMG_SIZE - nw) // 2, (IMG_SIZE - nh) // 2))
        arr = np.asarray(canvas, dtype=np.uint16)
        r = arr[:, :, 0] >> 3
        g = arr[:, :, 1] >> 2
        b = arr[:, :, 2] >> 3
        return ((r << 11) | (g << 5) | b).astype(np.uint16)


def rgb565_to_ch7(pixels: np.ndarray) -> np.ndarray:
    """Exact npu_top.sv hardware decoding from 16-bit RGB565 to 3x 7-bit unsigned channels (0..127)."""
    r = (pixels >> 11) & 31
    g = (pixels >> 5) & 63
    b = pixels & 31
    c0 = (r << 2) | (r >> 3)
    c1 = (g << 1) | (g >> 5)
    c2 = (b << 2) | (b >> 3)
    return np.stack([c0, c1, c2], axis=-1).astype(np.uint8)


def load_cached_splits():
    classes_meta = json.loads((SPLITS_DIR / "classes_10.json").read_text("utf-8"))
    records = json.loads((SPLITS_DIR / "splits_10cls.json").read_text("utf-8"))
    recs_by_sp = {"train": [], "val": [], "test": []}
    for r in records:
        recs_by_sp[r["split"]].append(r)

    if CACHE_PATH.exists():
        t0 = time.time()
        z = np.load(CACHE_PATH)
        data = {}
        for sp in ("train", "val", "test"):
            px16 = z[f"{sp}_px16"]
            ch7 = rgb565_to_ch7(px16)
            y = z[f"{sp}_y"]
            data[sp] = (ch7, px16, y, recs_by_sp[sp])
        print(f"Loaded RGB565 cache in {time.time()-t0:.2f}s", flush=True)
        return classes_meta, data

    t0 = time.time()
    save_dict = {}
    data = {}
    for sp in ("train", "val", "test"):
        px16_list = [to_rgb565_56(DATASET / r["rel_path"]) for r in recs_by_sp[sp]]
        px16 = np.stack(px16_list, axis=0)
        y = np.array([int(r["class_id"]) for r in recs_by_sp[sp]], dtype=np.int64)
        save_dict[f"{sp}_px16"] = px16
        save_dict[f"{sp}_y"] = y
        data[sp] = (rgb565_to_ch7(px16), px16, y, recs_by_sp[sp])
    np.savez_compressed(CACHE_PATH, **save_dict)
    print(f"Built and cached RGB565 56x56 tensors in {time.time()-t0:.1f}s", flush=True)
    return classes_meta, data


def gpu_augment(x: torch.Tensor, strong=True) -> torch.Tensor:
    n = x.shape[0]
    dev = x.device
    ang_lim = 0.28 if strong else 0.18
    angle = torch.empty(n, device=dev).uniform_(-ang_lim, ang_lim)
    sx = torch.empty(n, device=dev).uniform_(0.80, 1.20)
    sy = torch.empty(n, device=dev).uniform_(0.80, 1.20)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    sx_f = sx * flip
    tx = torch.empty(n, device=dev).uniform_(-0.12, 0.12)
    ty = torch.empty(n, device=dev).uniform_(-0.12, 0.12)

    c, s = angle.cos(), angle.sin()
    mat = torch.stack([c * sx_f, -s * sy, tx, s * sx_f, c * sy, ty], dim=1).reshape(n, 2, 3)
    grid = F.affine_grid(mat, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    gain = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.86, 1.14)
    offset = torch.empty(n, 1, 1, 1, device=dev).uniform_(-10.0, 10.0)
    x = (x * gain + offset).clamp(0.0, 127.0)

    if strong:
        mask = torch.rand(n, device=dev) < 0.25
        if mask.any():
            for idx in mask.nonzero(as_tuple=False).squeeze(1).tolist():
                eh = int(torch.randint(6, 15, (1,)).item())
                ew = int(torch.randint(6, 15, (1,)).item())
                ey = int(torch.randint(0, IMG_SIZE - eh, (1,)).item())
                ex = int(torch.randint(0, IMG_SIZE - ew, (1,)).item())
                fill = float(torch.randint(96, 128, (1,)).item())
                x[idx, :, ey:ey + eh, ex:ex + ew] = fill

    return x.round()


class NaiSortNet(nn.Module):
    def __init__(self, widths, num_classes=NUM_CLASSES, cosine=True):
        super().__init__()
        self.widths = tuple(widths)
        self.cosine = cosine
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        cin = 3
        for cout in self.widths:
            self.convs.append(nn.Conv2d(cin, cout, 3, stride=1, padding=0, bias=False))
            self.norms.append(nn.BatchNorm2d(cout))
            cin = cout
        self.head = nn.Linear(self.widths[-1] * 9, num_classes, bias=not cosine)

    def load_pretrained_npu_kernels(self, npz_path: Path):
        """Warm-start conv0..conv3 weights from M-CNN-NPU pretrained INT8 kernels."""
        z = np.load(npz_path)
        for i, conv in enumerate(self.convs):
            w_np = z[f"w{i}"].astype(np.float32)
            assert tuple(w_np.shape) == tuple(conv.weight.shape), (
                f"Shape mismatch on conv{i}: {w_np.shape} vs {conv.weight.shape}"
            )
            # Normalize std to Kaiming-like scale so BN & AdamW adapt smoothly
            w_t = torch.from_numpy(w_np)
            target_std = (2.0 / (w_t.shape[1] * 9.0)) ** 0.5
            w_t = w_t * (target_std / (w_t.std().clamp_min(1e-6)))
            conv.weight.data.copy_(w_t)
        print(f"Warm-started conv0..conv3 from {npz_path.name}!", flush=True)

    def features(self, x):
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = F.relu(norm(conv(x)))
            if i < 3:
                x = F.max_pool2d(x, 2)
        return x.flatten(1)

    def forward(self, x):
        feat = F.dropout(self.features(x / 127.0), p=0.18, training=self.training)
        if self.cosine:
            return 16.0 * F.linear(F.normalize(feat, dim=1), F.normalize(self.head.weight, dim=1))
        return self.head(feat)


def compute_metrics(preds: np.ndarray, targets: np.ndarray, num_classes=NUM_CLASSES):
    overall = float((preds == targets).mean())
    per_cls = []
    for c in range(num_classes):
        m = targets == c
        per_cls.append(float((preds[m] == c).mean()) if m.sum() > 0 else 0.0)
    return overall, float(np.mean(per_cls)), per_cls


def train_resnet_teacher(tx_gpu, ty_gpu, ty_np, vx_gpu, vy_np, ex_gpu, ey_np, cls_indices, cls_probs, device):
    """Fine-tune pretrained ResNet18 teacher (~25s on RTX 4060) for Knowledge Distillation."""
    print("\n--- Training ResNet18 Teacher (for Knowledge Distillation) ---", flush=True)
    t0 = time.time()
    weights = tv_models.ResNet18_Weights.DEFAULT
    teacher = tv_models.resnet18(weights=weights)
    teacher.fc = nn.Linear(teacher.fc.in_features, NUM_CLASSES)
    teacher = teacher.to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def prep(x127):
        x = F.interpolate(x127 / 127.0, size=(112, 112), mode="bilinear", align_corners=False)
        return (x - mean) / std

    opt = torch.optim.AdamW(teacher.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(100)
    best_sc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        teacher.train()
        for _ in range(55):
            chosen_cls = rng.choice(NUM_CLASSES, size=64, p=cls_probs)
            ids = [int(rng.choice(cls_indices[c])) for c in chosen_cls]
            bx = gpu_augment(tx_gpu[ids].float(), strong=True)
            by = ty_gpu[ids]
            logits = teacher(prep(bx))
            loss = F.cross_entropy(logits, by, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep in (6, 12, 18, epochs):
            teacher.eval()
            with torch.no_grad():
                vpreds = []
                for i in range(0, len(vx_gpu), 128):
                    vpreds.append(teacher(prep(vx_gpu[i:i + 128].float())).argmax(1).cpu().numpy())
                vpreds = np.concatenate(vpreds)
            ov, ma, _ = compute_metrics(vpreds, vy_np)
            sc = 0.55 * ov + 0.45 * ma
            print(f"  Teacher ep={ep:2d}/{epochs} | val_overall={ov*100:.2f}% val_macro={ma*100:.2f}%", flush=True)
            if sc > best_sc:
                best_sc = sc
                best_state = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}

    teacher.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    teacher.eval()
    with torch.no_grad():
        epreds = []
        for i in range(0, len(ex_gpu), 128):
            epreds.append(teacher(prep(ex_gpu[i:i + 128].float())).argmax(1).cpu().numpy())
        epreds = np.concatenate(epreds)
    t_ov, t_ma, t_per = compute_metrics(epreds, ey_np)
    print(
        f"--> ResNet18 Teacher done in {time.time()-t0:.1f}s | "
        f"test_overall={t_ov*100:.2f}% test_macro={t_ma*100:.2f}%",
        flush=True,
    )
    return teacher, prep, {"test_overall": round(t_ov * 100, 2), "test_macro": round(t_ma * 100, 2), "per_cls": [round(v * 100, 2) for v in t_per]}


@torch.no_grad()
def quantize_model(net: NaiSortNet, calib_x: torch.Tensor, shifts):
    net.eval()
    x = calib_x / 127.0
    scales = torch.full((3,), 127.0, device=x.device)
    model = {"shifts": np.array(shifts, dtype=np.int32)}

    for i, (conv, norm, shift) in enumerate(zip(net.convs, net.norms, shifts)):
        x = F.relu(norm(conv(x)))
        peak = torch.quantile(x[:, :, ::2, ::2].transpose(0, 1).flatten(1), 0.998, dim=1)
        gain = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        base = conv.weight * gain[:, None, None, None] * (2 ** shift) / scales[None, :, None, None]
        scales = torch.minimum(
            124.0 / peak.clamp_min(0.1),
            126.0 / base.abs().flatten(1).amax(1).clamp_min(1e-8),
        )
        w_q = (base * scales[:, None, None, None]).round().clamp(-127, 127).to(torch.int8)
        b_f = (norm.bias - gain * norm.running_mean) * scales * (2 ** shift)
        b_q = (b_f + 2 ** (shift - 1)).round().to(torch.int32)
        model[f"w{i}"] = w_q.cpu().numpy()
        model[f"b{i}"] = b_q.cpu().numpy()
        if i < 3:
            x = F.max_pool2d(x, 2)

    head_w = F.normalize(net.head.weight, dim=1) if net.cosine else net.head.weight
    head_w = head_w / scales.repeat_interleave(9)[None, :]
    unit = 126.0 / head_w.abs().max().clamp_min(1e-8)
    model["wf"] = (head_w * unit).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
    if net.cosine or net.head.bias is None:
        model["bf"] = np.zeros(NUM_CLASSES, dtype=np.int32)
    else:
        model["bf"] = (net.head.bias * unit).round().to(torch.int32).cpu().numpy()
    return model


@torch.no_grad()
def int8_forward_gpu(x_u8: torch.Tensor, model: dict, return_feat=False):
    dev = x_u8.device
    x = x_u8.float()
    shifts = model["shifts"].tolist()
    for i, shift in enumerate(shifts):
        w = torch.from_numpy(model[f"w{i}"]).to(dev).float()
        b = torch.from_numpy(model[f"b{i}"]).to(dev).float()
        acc = F.conv2d(x, w, b, stride=1, padding=0)
        x = torch.floor(acc / float(2 ** shift)).clamp(0.0, 127.0)
        if i < 3:
            x = F.max_pool2d(x, 2)
    feat = x.flatten(1)
    if return_feat:
        return feat
    wf = torch.from_numpy(model["wf"]).to(dev).float()
    bf = torch.from_numpy(model["bf"]).to(dev).float()
    return F.linear(feat, wf, bf)


@torch.no_grad()
def refit_fc_head(model, tx_gpu, ty_np, vx_gpu, vy_np):
    feats = []
    for i in range(0, len(tx_gpu), 256):
        feats.append(int8_forward_gpu(tx_gpu[i:i + 256], model, return_feat=True).cpu().double())
    X = torch.cat(feats, dim=0)
    y = torch.from_numpy(ty_np)

    counts = np.bincount(ty_np, minlength=NUM_CLASSES).astype(np.float64)
    cls_w = 1.0 / np.power(np.maximum(counts, 1.0), 0.72)
    w = torch.from_numpy(cls_w[ty_np])
    w = w / w.sum()

    mean = (w[:, None] * X).sum(0)
    Xc = X - mean
    cov = (Xc * w[:, None]).T @ Xc
    var = cov.diag().mean().clamp_min(1e-6) * torch.eye(X.shape[1], dtype=torch.float64)
    onehot = F.one_hot(y, NUM_CLASSES).double()
    cls_prior = (w[:, None] * onehot).sum(0)
    rhs = (Xc * w[:, None]).T @ (onehot - cls_prior)

    best_ov, best_ma, _ = compute_metrics(
        int8_forward_gpu(vx_gpu, model).argmax(1).cpu().numpy(), vy_np
    )
    best_sc = 0.55 * best_ov + 0.45 * best_ma
    best_model = dict(model)

    vfeat = int8_forward_gpu(vx_gpu, model, return_feat=True).cpu().float()
    for lam in (0.05, 0.2, 1.0, 5.0, 15.0):
        W = torch.linalg.solve(cov + lam * var, rhs)
        b = cls_prior - mean @ W
        scale = 126.0 / W.abs().max().clamp_min(1e-8)
        wf = (W.T * scale).round().clamp(-127, 127).to(torch.int8)
        bf = (b * scale).round().to(torch.int32)
        preds = F.linear(vfeat, wf.float(), bf.float()).argmax(1).numpy()
        ov, ma, _ = compute_metrics(preds, vy_np)
        sc = 0.55 * ov + 0.45 * ma
        if sc > best_sc:
            best_sc = sc
            best_model = dict(model, wf=wf.numpy(), bf=bf.numpy())
            print(f"  [refit lam={lam}] val_overall={ov*100:.2f}% val_macro={ma*100:.2f}%", flush=True)
    return best_model


def train_student(
    name, widths, shifts, warm_start_npz, teacher, prep_fn,
    tx_gpu, ty_gpu, ty_np, vx_gpu, vy_np, calib_x, cls_indices, cls_probs, device,
    epochs=170, seed=2026
):
    print(f"\n--- Training FPGA Student: {name} widths={widths} shifts={shifts} ---", flush=True)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    net = NaiSortNet(widths, NUM_CLASSES, cosine=True).to(device)
    if warm_start_npz is not None:
        net.load_pretrained_npu_kernels(warm_start_npz)

    opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    steps_per_epoch = 60
    batch_size = 64
    T_kd = 3.5
    alpha_kd = 0.55

    hist = []
    best_sc = -1.0
    best_qmodel = None

    for ep in range(1, epochs + 1):
        net.train()
        for _ in range(steps_per_epoch):
            chosen_cls = rng.choice(NUM_CLASSES, size=batch_size, p=cls_probs)
            ids = [int(rng.choice(cls_indices[c])) for c in chosen_cls]
            bx = gpu_augment(tx_gpu[ids].float(), strong=True)
            by = ty_gpu[ids]

            # Teacher soft targets on the exact same augmented batch!
            with torch.no_grad():
                t_logits = teacher(prep_fn(bx))

            s_logits = net(bx)
            ce_loss = F.cross_entropy(s_logits, by, label_smoothing=0.04)
            kd_loss = F.kl_div(
                F.log_softmax(s_logits / T_kd, dim=1),
                F.softmax(t_logits / T_kd, dim=1),
                reduction="batchmean",
            ) * (T_kd * T_kd)
            loss = (1.0 - alpha_kd) * ce_loss + alpha_kd * kd_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            qm = quantize_model(net, calib_x, shifts)
            vpreds = int8_forward_gpu(vx_gpu, qm).argmax(1).cpu().numpy()
            ov, ma, _ = compute_metrics(vpreds, vy_np)
            sc = 0.55 * ov + 0.45 * ma
            hist.append({"step": ep, "val_overall": ov, "val_macro": ma})
            if sc > best_sc:
                best_sc = sc
                best_qmodel = qm
            if ep % 30 == 0 or ep == epochs:
                print(
                    f"  {name} ep={ep:3d}/{epochs} | INT8 val_overall={ov*100:.2f}% val_macro={ma*100:.2f}%",
                    flush=True,
                )

    best_qmodel = refit_fc_head(best_qmodel, tx_gpu, ty_np, vx_gpu, vy_np)
    print(f"--> {name} done in {time.time()-t0:.1f}s | best_val_score={best_sc:.4f}", flush=True)
    return best_qmodel, hist, best_sc


def write_packed_mem(path: Path, rows: np.ndarray, bits: int):
    """Exact M-CNN-NPU npu_top.sv ROM packing: MSB = highest channel, LSB = channel 0."""
    rows = np.asarray(rows).reshape(len(rows), -1)
    mask = (1 << bits) - 1
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in rows:
            f.write("".join(f"{int(v) & mask:0{bits // 4}x}" for v in row[::-1]) + "\n")


def export_npu_top_mem(model: dict, mem_dir: Path):
    """Export weights & biases in EXACT M-CNN-NPU npu_top.sv packed .mem format!"""
    mem_dir.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        w = model[f"w{i}"].astype(np.int8)  # (Cout, Cin, 3, 3)
        # npu_conv_multi reads addr = (cin * 9 + ky * 3 + kx), returning Cout packed 8-bit weights
        cout, cin, kh, kw = w.shape
        w_rows = w.reshape(cout, cin * kh * kw).T  # (Cin*9, Cout)
        write_packed_mem(mem_dir / f"conv{i}_weights.mem", w_rows, 8)
        b = model[f"b{i}"].astype(np.int32).reshape(1, -1)  # (1, Cout)
        write_packed_mem(mem_dir / f"conv{i}_bias.mem", b, 32)

    wf = model["wf"].astype(np.int8)  # (CLASSES, FEATURES)
    write_packed_mem(mem_dir / "fc_weights.mem", wf.T, 8)  # (FEATURES, CLASSES)
    bf = model["bf"].astype(np.int32).reshape(1, -1)  # (1, CLASSES)
    write_packed_mem(mem_dir / "fc_bias.mem", bf, 32)


def exact_npu_integer_forward(px16: np.ndarray, model: dict) -> np.ndarray:
    """100% pure integer forward using M-CNN-NPU's exact sliding window & arithmetic right shift."""
    from numpy.lib.stride_tricks import sliding_window_view
    x = rgb565_to_ch7(px16).transpose(2, 0, 1).astype(np.int32)
    shifts = model["shifts"].tolist()
    for i, shift in enumerate(shifts):
        w = model[f"w{i}"].astype(np.int32)
        b = model[f"b{i}"].astype(np.int32)
        windows = sliding_window_view(x, (3, 3), axis=(1, 2))
        sums = np.einsum("cyxij,ocij->oyx", windows, w, dtype=np.int32, optimize=False)
        x = ((sums + b[:, None, None]) >> int(shift)).clip(0, 127).astype(np.int32)
        if i < 3:
            half = x.shape[1] // 2
            x = x[:, : 2 * half, : 2 * half].reshape(len(x), half, 2, half, 2).max(axis=(2, 4))
    return (model["wf"].astype(np.int32) @ x.ravel().astype(np.int32) + model["bf"].astype(np.int32)).astype(np.int32)


def plot_v2_reports(classes_meta, best_name, history, test_preds, test_targets, test_scores, test_imgs, comparison):
    cn_names = [m["class_name"].replace("_", " ").title() for m in classes_meta]

    # 1. Training curves
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=240)
    steps = [h["step"] for h in history]
    ax.plot(steps, [h["val_overall"] * 100 for h in history], label="INT8 validation accuracy (%)", color="#1f77b4", lw=2.3)
    ax.plot(steps, [h["val_macro"] * 100 for h in history], label="INT8 validation macro recall (10 classes, %)", color="#ff7f0e", lw=2.3, ls="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"10-class FPGA CNN training ({best_name})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_ylim(0, 102)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png")
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int32)
    for t, p in zip(test_targets, test_preds):
        cm[t, p] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=240)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1.0)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(cn_names, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(cn_names, fontsize=10)
    ax.set_xlabel("Predicted class (FPGA INT8)")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"10-class test set ({best_name})")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            cnt = cm[i, j]
            pct = cm_norm[i, j] * 100
            txt = f"{pct:.0f}%\n({cnt})" if cnt > 0 else "0"
            color = "white" if cm_norm[i, j] > 0.52 else "#222222"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall by row")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_10cls.png")
    plt.close(fig)

    # 3. Per-class accuracy bar chart
    ov, ma, per_cls = compute_metrics(test_preds, test_targets)
    fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=240)
    x = np.arange(NUM_CLASSES)
    bars = ax.bar(x, [v * 100 for v in per_cls], color="#2a9d8f", edgecolor="#1d3557", width=0.62)
    ax.axhline(ov * 100, color="#e63946", ls="--", lw=1.7, label=f"Test accuracy: {ov*100:.2f}%")
    ax.axhline(ma * 100, color="#f4a261", ls=":", lw=1.9, label=f"Macro recall (10 classes): {ma*100:.2f}%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{cn_names[i]}\n(n={int((test_targets==i).sum())})" for i in range(NUM_CLASSES)], fontsize=9)
    ax.set_ylabel("Test recall (%)")
    ax.set_ylim(0, 114)
    ax.set_title(f"Test recall by class ({best_name})")
    ax.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, per_cls):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 100 + 2, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "per_class_accuracy.png")
    plt.close(fig)

    # 4. Sample predictions grid (clean spacing, zero title overlap!)
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 6.4), dpi=220)
    for c in range(NUM_CLASSES):
        ax = axes[c // 5, c % 5]
        idxs = np.where(test_targets == c)[0]
        correct_idxs = [i for i in idxs if test_preds[i] == c]
        pick = correct_idxs[0] if correct_idxs else idxs[0]
        img_disp = (test_imgs[pick].astype(np.uint16) * 2).clip(0, 255).astype(np.uint8)
        pred_c = int(test_preds[pick])
        s = test_scores[pick]
        order = np.argsort(s)[::-1]
        margin = int(s[order[0]] - s[order[1]])
        ax.imshow(img_disp)
        ok = pred_c == c
        ax.set_title(
            f"True: {cn_names[c]} / Pred: {cn_names[pred_c]}\nMargin = {margin}",
            fontsize=9.2,
            color="#1b7a3d" if ok else "#c1121f",
            fontweight="bold",
            pad=6,
        )
        ax.axis("off")
    fig.suptitle(f"10-class INT8 test predictions ({best_name})", fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.03, wspace=0.14, hspace=0.34)
    fig.savefig(OUT_DIR / "sample_predictions_grid.png")
    plt.close(fig)

    # 5. Ablation comparison chart (V1 Scratch vs Transfer+KD vs Wide+KD vs ResNet18 Teacher)
    fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=240)
    labels = [c["label"] for c in comparison]
    ovs = [c["test_overall"] for c in comparison]
    mas = [c["test_macro"] for c in comparison]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, ovs, width=w, label="Test accuracy (%)", color="#264653")
    b2 = ax.bar(x + w / 2, mas, width=w, label="Macro recall (10 classes, %)", color="#2a9d8f")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Training from scratch, kernel transfer and ResNet18 distillation")
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_comparison.png")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    classes_meta, data = load_cached_splits()

    tx_np, _, ty_np, _ = data["train"]
    vx_np, _, vy_np, _ = data["val"]
    ex_np, ex_px16, ey_np, e_recs = data["test"]

    tx_gpu = torch.from_numpy(tx_np).permute(0, 3, 1, 2).to(device)
    vx_gpu = torch.from_numpy(vx_np).permute(0, 3, 1, 2).to(device)
    ex_gpu = torch.from_numpy(ex_np).permute(0, 3, 1, 2).to(device)
    ty_gpu = torch.from_numpy(ty_np).to(device)

    cls_indices = [np.where(ty_np == c)[0] for c in range(NUM_CLASSES)]
    cls_counts = np.array([len(ix) for ix in cls_indices], dtype=np.float64)
    # Balanced sampling: gentler exponent 0.30 gives strong representation to rare classes without starving major classes
    cls_probs = np.power(cls_counts, 0.30)
    cls_probs /= cls_probs.sum()

    rng_cal = np.random.default_rng(42)
    cal_ids = []
    for c in range(NUM_CLASSES):
        take = rng_cal.choice(cls_indices[c], size=16, replace=len(cls_indices[c]) < 16)
        cal_ids.extend(take.tolist())
    calib_x = tx_gpu[cal_ids].float()

    # 1. Train ResNet18 Teacher
    teacher, prep_fn, teacher_res = train_resnet_teacher(
        tx_gpu, ty_gpu, ty_np, vx_gpu, vy_np, ex_gpu, ey_np, cls_indices, cls_probs, device
    )

    # 2. Student A: Exact M-CNN-NPU (12,24,40,48) Warm-Start Transfer + ResNet18 KD
    model_a, hist_a, val_sc_a = train_student(
        "Transfer_NPU_12_24_40_48_KD",
        widths=(12, 24, 40, 48),
        shifts=(6, 7, 9, 8),
        warm_start_npz=PRETRAINED_NPU,
        teacher=teacher,
        prep_fn=prep_fn,
        tx_gpu=tx_gpu, ty_gpu=ty_gpu, ty_np=ty_np,
        vx_gpu=vx_gpu, vy_np=vy_np, calib_x=calib_x,
        cls_indices=cls_indices, cls_probs=cls_probs, device=device,
        epochs=170, seed=2026,
    )

    # 3. Student B: Wider (16,32,48,64) + ResNet18 KD
    model_b, hist_b, val_sc_b = train_student(
        "Wide_NPU_16_32_48_64_KD",
        widths=(16, 32, 48, 64),
        shifts=(6, 7, 8, 8),
        warm_start_npz=None,
        teacher=teacher,
        prep_fn=prep_fn,
        tx_gpu=tx_gpu, ty_gpu=ty_gpu, ty_np=ty_np,
        vx_gpu=vx_gpu, vy_np=vy_np, calib_x=calib_x,
        cls_indices=cls_indices, cls_probs=cls_probs, device=device,
        epochs=170, seed=2027,
    )

    # Evaluate both students on test set
    res_list = []
    for tag, m, widths, hist, vsc in [
        ("Transfer+KD (12-24-40-48, 33KiB)", model_a, (12, 24, 40, 48), hist_a, val_sc_a),
        ("Wide+KD (16-32-48-64, 52KiB)", model_b, (16, 32, 48, 64), hist_b, val_sc_b),
    ]:
        logits = int8_forward_gpu(ex_gpu, m).cpu().numpy()
        preds = logits.argmax(1)
        ov, ma, per = compute_metrics(preds, ey_np)
        res_list.append((tag, m, widths, hist, vsc, logits, preds, ov, ma, per))
        print(f"TEST [{tag}]: overall={ov*100:.2f}% | macro={ma*100:.2f}%", flush=True)

    # Pick winner by validation composite score (no test leakage in model selection!)
    winner = max(res_list, key=lambda x: x[4])
    best_name, best_model, best_widths, best_hist, _, test_logits, test_preds, test_ov, test_ma, test_per = winner
    print(f"\n>>> SELECTED WINNER (by val): {best_name} | test_overall={test_ov*100:.2f}% test_macro={test_ma*100:.2f}%", flush=True)

    # Bit-exact verification using exact RGB565 integer forward + export golden RGB565 frames!
    golden_dir = OUT_DIR / "golden_vectors"
    golden_dir.mkdir(parents=True, exist_ok=True)
    golden_manifest = []
    bit_exact = 0
    for c in range(NUM_CLASSES):
        idxs = np.where(ey_np == c)[0]
        correct_idxs = [i for i in idxs if test_preds[i] == c]
        pick = int(correct_idxs[0] if correct_idxs else idxs[0])
        scores_i32 = exact_npu_integer_forward(ex_px16[pick], best_model)
        gpu_i32 = np.round(test_logits[pick]).astype(np.int32)
        if np.array_equal(scores_i32, gpu_i32):
            bit_exact += 1
        # Save 56x56 RGB565 hex frame (3136 lines of 4 hex chars) directly readable by npu_top_tb.sv!
        mem_path = golden_dir / f"frame_cls{c}_{classes_meta[c]['class_name']}.mem"
        with mem_path.open("w", encoding="ascii", newline="\n") as f:
            for pix in ex_px16[pick].reshape(-1):
                f.write(f"{int(pix) & 0xFFFF:04x}\n")
        order = np.argsort(scores_i32)[::-1]
        golden_manifest.append({
            "class_id": c,
            "class_name": classes_meta[c]["class_name"],
            "cn_name": classes_meta[c]["cn_name"],
            "plc_lane_index": c,
            "sample_id": e_recs[pick]["sample_id"],
            "image_rel_path": e_recs[pick]["rel_path"],
            "frame_mem": mem_path.name,
            "expected_pred": int(order[0]),
            "expected_top1_score": int(scores_i32[order[0]]),
            "expected_top2_score": int(scores_i32[order[1]]),
            "expected_margin": int(scores_i32[order[0]] - scores_i32[order[1]]),
            "expected_scores": [int(v) for v in scores_i32],
        })

    print(f"Pure-integer RGB565 bit-exact verification: {bit_exact}/{NUM_CLASSES} exact match!", flush=True)

    # Export npz + exact npu_top.sv packed .mem files
    np.savez_compressed(OUT_DIR / "integer_model.npz", **best_model)
    export_npu_top_mem(best_model, OUT_DIR / "mem")
    (golden_dir / "golden_manifest.json").write_text(
        json.dumps(golden_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total_w = sum(best_model[k].size for k in ("w0", "w1", "w2", "w3", "wf"))
    total_b = sum(best_model[k].size for k in ("b0", "b1", "b2", "b3", "bf"))
    total_bytes = total_w + total_b * 4

    comparison = [
        {"label": "V1 Scratch\n(16-32-48-64\nINT8)", "test_overall": 80.48, "test_macro": 57.79},
        {"label": "V2 Transfer + KD\n(12-24-40-48\nINT8 33KiB)", "test_overall": round(res_list[0][7] * 100, 2), "test_macro": round(res_list[0][8] * 100, 2)},
        {"label": "V2 Wide + KD\n(16-32-48-64\nINT8 52KiB)", "test_overall": round(res_list[1][7] * 100, 2), "test_macro": round(res_list[1][8] * 100, 2)},
        {"label": "ResNet18 teacher\n(FP32 44MB\ntraining only)", "test_overall": teacher_res["test_overall"], "test_macro": teacher_res["test_macro"]},
    ]

    report = {
        "selected_model": best_name,
        "widths": list(best_widths),
        "shifts": best_model["shifts"].tolist(),
        "num_classes": NUM_CLASSES,
        "total_weights": int(total_w),
        "total_biases": int(total_b),
        "quantized_rom_bytes": int(total_bytes),
        "bit_exact_verified": f"{bit_exact}/{NUM_CLASSES}",
        "test_10cls_overall_acc": round(test_ov * 100, 2),
        "test_10cls_macro_acc": round(test_ma * 100, 2),
        "ablation_comparison": comparison,
        "per_class_test": [
            {
                "class_id": i,
                "class_name": classes_meta[i]["class_name"],
                "cn_name": classes_meta[i]["cn_name"],
                "test_count": int((ey_np == i).sum()),
                "correct": int(((ey_np == i) & (test_preds == i)).sum()),
                "accuracy_pct": round(test_per[i] * 100, 2),
            }
            for i in range(NUM_CLASSES)
        ],
    }
    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    (OUT_DIR / "classes_10.json").write_text(json.dumps(classes_meta, ensure_ascii=False, indent=2), "utf-8")

    plot_v2_reports(classes_meta, best_name, best_hist, test_preds, ey_np, test_logits, ex_np, comparison)

    print("\n=== V2 FINAL SUMMARY ===")
    print(f"Winner: {best_name} | ROM: {total_bytes/1024:.2f} KiB")
    print(f"Test Overall: {test_ov*100:.2f}% | Test Macro: {test_ma*100:.2f}%")
    for item in report["per_class_test"]:
        print(
            f"  [{item['class_id']}] {item['class_name']:14s} ({item['cn_name']:6s}): "
            f"{item['correct']:3d}/{item['test_count']:3d} ({item['accuracy_pct']:5.1f}%)"
        )


if __name__ == "__main__":
    main()
