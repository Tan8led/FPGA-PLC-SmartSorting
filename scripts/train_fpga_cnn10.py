import json
import math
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

# Configure Chinese font support on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
SPLITS_DIR = DATASET / "splits_10cls"
OUT_DIR = ROOT / "model" / "cnn10_int8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 56
WIDTHS = (16, 32, 48, 64)
SHIFTS = (6, 7, 8, 8)
NUM_CLASSES = 10

LANE_MAP = {
    "lane1_nailong": (0, "Lane 1 - Nailong"),
    "lane2_frog": (1, "Lane 2 - Frog family"),
    "lane3_cute": (2, "Lane 3 - Round characters"),
    "lane4_reject_special": (3, "Lane 4 - Reject / special handling"),
}


def preprocess_image(path: Path) -> np.ndarray:
    """Resize preserving aspect ratio onto 56x56 white canvas, quantize to 0..127 (INT8 positive)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = (IMG_SIZE - 4) / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
        canvas.paste(resized, ((IMG_SIZE - nw) // 2, (IMG_SIZE - nh) // 2))
        arr = np.asarray(canvas, dtype=np.uint8)
        # Map 0..255 -> 0..127 (right shift by 1 bit, exact hardware-friendly INT8 unsigned activation)
        return (arr >> 1).astype(np.uint8)


def load_splits():
    classes_meta = json.loads((SPLITS_DIR / "classes_10.json").read_text("utf-8"))
    records = json.loads((SPLITS_DIR / "splits_10cls.json").read_text("utf-8"))

    splits_x = {"train": [], "val": [], "test": []}
    splits_y = {"train": [], "val": [], "test": []}
    splits_rec = {"train": [], "val": [], "test": []}

    t0 = time.time()
    for r in records:
        sp = r["split"]
        img = preprocess_image(DATASET / r["rel_path"])
        splits_x[sp].append(img)
        splits_y[sp].append(int(r["class_id"]))
        splits_rec[sp].append(r)

    data = {}
    for sp in ("train", "val", "test"):
        arr = np.stack(splits_x[sp], axis=0)  # (N, 56, 56, 3) uint8 in 0..127
        lbl = np.array(splits_y[sp], dtype=np.int64)
        data[sp] = (arr, lbl, splits_rec[sp])
    print(
        f"Loaded 56x56 tensors in {time.time()-t0:.1f}s | "
        f"train={len(data['train'][1])} val={len(data['val'][1])} test={len(data['test'][1])}",
        flush=True,
    )
    return classes_meta, data


class NaiSortNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, cosine=True):
        super().__init__()
        self.cosine = cosine
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        cin = 3
        for cout in WIDTHS:
            self.convs.append(nn.Conv2d(cin, cout, 3, stride=1, padding=0, bias=False))
            self.norms.append(nn.BatchNorm2d(cout))
            cin = cout
        self.head = nn.Linear(WIDTHS[-1] * 9, num_classes, bias=not cosine)

    def features(self, x):
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = F.relu(norm(conv(x)))
            if i < 3:
                x = F.max_pool2d(x, 2)
        return x.flatten(1)

    def forward(self, x):
        feat = F.dropout(self.features(x / 127.0), p=0.20, training=self.training)
        if self.cosine:
            return 16.0 * F.linear(F.normalize(feat, dim=1), F.normalize(self.head.weight, dim=1))
        return self.head(feat)


def gpu_augment(x: torch.Tensor) -> torch.Tensor:
    """Fast batched GPU augmentation on x in (N, 3, 56, 56) float range 0..127."""
    n = x.shape[0]
    dev = x.device
    angle = torch.empty(n, device=dev).uniform_(-0.26, 0.26)  # +/- 15 deg
    sx = torch.empty(n, device=dev).uniform_(0.82, 1.18)
    sy = torch.empty(n, device=dev).uniform_(0.82, 1.18)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    sx_f = sx * flip
    tx = torch.empty(n, device=dev).uniform_(-0.12, 0.12)
    ty = torch.empty(n, device=dev).uniform_(-0.12, 0.12)

    c, s = angle.cos(), angle.sin()
    mat = torch.stack([c * sx_f, -s * sy, tx, s * sx_f, c * sy, ty], dim=1).reshape(n, 2, 3)
    grid = F.affine_grid(mat, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Color gain + brightness offset
    gain = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.86, 1.14)
    offset = torch.empty(n, 1, 1, 1, device=dev).uniform_(-10.0, 10.0)
    x = (x * gain + offset).clamp(0.0, 127.0)

    # Random erasing (p=0.25)
    mask = torch.rand(n, device=dev) < 0.25
    if mask.any():
        idxs = mask.nonzero(as_tuple=False).squeeze(1)
        for idx in idxs.tolist():
            eh = int(torch.randint(6, 15, (1,)).item())
            ew = int(torch.randint(6, 15, (1,)).item())
            ey = int(torch.randint(0, IMG_SIZE - eh, (1,)).item())
            ex = int(torch.randint(0, IMG_SIZE - ew, (1,)).item())
            fill = float(torch.randint(90, 128, (1,)).item())
            x[idx, :, ey:ey + eh, ex:ex + ew] = fill

    return x.round()


@torch.no_grad()
def quantize_model(net: NaiSortNet, calib_x: torch.Tensor):
    """Fuse BN and quantize Conv/FC into pure INT8 weights + INT32 biases + fixed bit shifts."""
    net.eval()
    x = calib_x / 127.0
    scales = torch.full((3,), 127.0, device=x.device)
    model = {"shifts": np.array(SHIFTS, dtype=np.int32)}

    for i, (conv, norm, shift) in enumerate(zip(net.convs, net.norms, SHIFTS)):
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
    """Exact hardware integer simulation (floor division by 2**shift, clamp 0..127) on GPU."""
    dev = x_u8.device
    x = x_u8.float()
    for i, shift in enumerate(SHIFTS):
        w = torch.from_numpy(model[f"w{i}"]).to(dev).float()
        b = torch.from_numpy(model[f"b{i}"]).to(dev).float()
        # Conv2d with exact integer operands fits exactly in float32 mantissa (24 bits, max acc < 2^21)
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


def exact_int64_forward_single(img_hwc_u8: np.ndarray, model: dict):
    """100% pure integer (int64/int32) reference forward for a single (56,56,3) image + layer dumps."""
    x = img_hwc_u8.transpose(2, 0, 1).astype(np.int64)  # (C, H, W)
    dumps = {"input": x.copy()}
    for i, shift in enumerate(SHIFTS):
        w = model[f"w{i}"].astype(np.int64)  # (Cout, Cin, 3, 3)
        b = model[f"b{i}"].astype(np.int64)  # (Cout,)
        cout, cin, kh, kw = w.shape
        _, h, w_in = x.shape
        oh, ow = h - 2, w_in - 2
        out = np.zeros((cout, oh, ow), dtype=np.int64)
        for r in range(oh):
            for c in range(ow):
                patch = x[:, r:r + 3, c:c + 3]  # (Cin, 3, 3)
                acc = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b
                # Exact arithmetic right shift + ReLU + saturate 0..127
                q = np.clip(acc >> shift, 0, 127)
                out[:, r, c] = q
        dumps[f"conv{i}"] = out.copy()
        if i < 3:
            ph, pw = oh // 2, ow // 2
            pooled = out[:, :ph * 2, :pw * 2].reshape(cout, ph, 2, pw, 2).max(axis=(2, 4))
            x = pooled
            dumps[f"pool{i}"] = x.copy()
        else:
            x = out
    flat = x.reshape(-1).astype(np.int64)
    wf = model["wf"].astype(np.int64)
    bf = model["bf"].astype(np.int64)
    scores = wf @ flat + bf
    dumps["fc_scores"] = scores.copy()
    return scores.astype(np.int32), dumps


def compute_metrics(preds: np.ndarray, targets: np.ndarray, num_classes=NUM_CLASSES):
    overall = float((preds == targets).mean())
    per_cls = []
    for c in range(num_classes):
        mask = targets == c
        if mask.sum() > 0:
            per_cls.append(float((preds[mask] == c).mean()))
        else:
            per_cls.append(0.0)
    macro = float(np.mean(per_cls))
    return overall, macro, per_cls


@torch.no_grad()
def refit_fc_head(model, tx_gpu, ty_np, vx_gpu, vy_np):
    """Ridge regression refit of FC layer on quantized INT8 features to boost INT8 accuracy."""
    # Extract features in chunks
    feats = []
    for i in range(0, len(tx_gpu), 256):
        feats.append(int8_forward_gpu(tx_gpu[i:i + 256], model, return_feat=True).cpu().double())
    X = torch.cat(feats, dim=0)  # (N, 576)
    y = torch.from_numpy(ty_np)

    # Balanced sample weights
    counts = np.bincount(ty_np, minlength=NUM_CLASSES).astype(np.float64)
    cls_w = 1.0 / np.power(np.maximum(counts, 1.0), 0.75)
    w = torch.from_numpy(cls_w[ty_np])
    w = w / w.sum()

    mean = (w[:, None] * X).sum(0)
    Xc = X - mean
    cov = (Xc * w[:, None]).T @ Xc
    var = cov.diag().mean().clamp_min(1e-6) * torch.eye(X.shape[1], dtype=torch.float64)

    onehot = F.one_hot(y, NUM_CLASSES).double()
    cls_prior = (w[:, None] * onehot).sum(0)
    rhs = (Xc * w[:, None]).T @ (onehot - cls_prior)

    best_overall, best_macro, _ = compute_metrics(
        int8_forward_gpu(vx_gpu, model).argmax(1).cpu().numpy(), vy_np
    )
    best_score = 0.55 * best_overall + 0.45 * best_macro
    best_model = dict(model)

    vfeat = int8_forward_gpu(vx_gpu, model, return_feat=True).cpu().float()
    for lam in (0.05, 0.2, 1.0, 5.0, 20.0):
        W = torch.linalg.solve(cov + lam * var, rhs)  # (576, 10)
        b = cls_prior - mean @ W
        scale = 126.0 / W.abs().max().clamp_min(1e-8)
        wf = (W.T * scale).round().clamp(-127, 127).to(torch.int8)
        bf = (b * scale).round().to(torch.int32)
        logits = F.linear(vfeat, wf.float(), bf.float()).argmax(1).numpy()
        ov, ma, _ = compute_metrics(logits, vy_np)
        sc = 0.55 * ov + 0.45 * ma
        if sc > best_score:
            best_score = sc
            best_overall, best_macro = ov, ma
            best_model = dict(model, wf=wf.numpy(), bf=bf.numpy())
            print(f"  [refit_head lam={lam}] val_overall={ov*100:.2f}% val_macro={ma*100:.2f}%", flush=True)
    return best_model


def export_mem_files(model: dict, mem_dir: Path):
    mem_dir.mkdir(parents=True, exist_ok=True)
    # Signed 8-bit hex (2 chars) and signed 32-bit hex (8 chars)
    for i in range(4):
        w = model[f"w{i}"].astype(np.int8).flatten()
        b = model[f"b{i}"].astype(np.int32).flatten()
        with open(mem_dir / f"conv{i}_weights.mem", "w", encoding="ascii") as f:
            for v in w:
                f.write(f"{int(v) & 0xFF:02x}\n")
        with open(mem_dir / f"conv{i}_bias.mem", "w", encoding="ascii") as f:
            for v in b:
                f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")
    wf = model["wf"].astype(np.int8).flatten()
    bf = model["bf"].astype(np.int32).flatten()
    with open(mem_dir / "fc_weights.mem", "w", encoding="ascii") as f:
        for v in wf:
            f.write(f"{int(v) & 0xFF:02x}\n")
    with open(mem_dir / "fc_bias.mem", "w", encoding="ascii") as f:
        for v in bf:
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")


def plot_reports(classes_meta, history, test_preds, test_targets, test_scores, test_imgs, test_recs):
    cn_names = [m["class_name"].replace("_", " ").title() for m in classes_meta]

    # 1. Training curves
    fig, ax1 = plt.subplots(figsize=(9, 4.8), dpi=240)
    epochs = [h["step"] for h in history]
    ax1.plot(epochs, [h["val_overall"] * 100 for h in history], label="INT8 validation accuracy (%)", color="#1f77b4", lw=2.2)
    ax1.plot(epochs, [h["val_macro"] * 100 for h in history], label="INT8 validation macro recall (%)", color="#ff7f0e", lw=2.2, ls="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("10-class FPGA CNN training (INT8 simulation)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")
    ax1.set_ylim(0, 102)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png")
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int32)
    for t, p in zip(test_targets, test_preds):
        cm[t, p] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=240)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1.0)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(cn_names, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(cn_names, fontsize=10)
    ax.set_xlabel("Predicted class (FPGA INT8)")
    ax.set_ylabel("Ground truth")
    ax.set_title("10-class test set (recall and sample count)")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            cnt = cm[i, j]
            pct = cm_norm[i, j] * 100
            txt = f"{pct:.0f}%\n({cnt})" if cnt > 0 else "0"
            color = "white" if cm_norm[i, j] > 0.52 else "#222222"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row fraction")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_10cls.png")
    plt.close(fig)

    # 3. Per-class accuracy bar chart
    ov, ma, per_cls = compute_metrics(test_preds, test_targets)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=240)
    x = np.arange(NUM_CLASSES)
    bars = ax.bar(x, [v * 100 for v in per_cls], color="#2a9d8f", edgecolor="#1d3557", width=0.62)
    ax.axhline(ov * 100, color="#e63946", ls="--", lw=1.6, label=f"Test accuracy: {ov*100:.1f}%")
    ax.axhline(ma * 100, color="#f4a261", ls=":", lw=1.8, label=f"Macro recall (10 classes): {ma*100:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{cn_names[i]}\n(n={int((test_targets==i).sum())})" for i in range(NUM_CLASSES)], fontsize=9)
    ax.set_ylabel("Test recall (%)")
    ax.set_ylim(0, 112)
    ax.set_title("INT8 test recall by class")
    ax.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, per_cls):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 100 + 2, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "per_class_accuracy.png")
    plt.close(fig)

    # 4. Sample predictions showcase (1 representative test image per class, 2x5 grid)
    fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.6), dpi=220)
    for c in range(NUM_CLASSES):
        ax = axes[c // 5, c % 5]
        idxs = np.where(test_targets == c)[0]
        # Prefer a correctly classified sample if available
        correct_idxs = [i for i in idxs if test_preds[i] == c]
        pick = correct_idxs[0] if correct_idxs else idxs[0]
        img_disp = (test_imgs[pick].astype(np.uint16) * 2).clip(0, 255).astype(np.uint8)
        pred_c = int(test_preds[pick])
        s = test_scores[pick]
        order = np.argsort(s)[::-1]
        margin = int(s[order[0]] - s[order[1]])
        ax.imshow(img_disp)
        ok = pred_c == c
        title_color = "#1b7a3d" if ok else "#c1121f"
        ax.set_title(
            f"True: {cn_names[c]} | Pred: {cn_names[pred_c]}\nMargin = {margin}",
            fontsize=9.5,
            color=title_color,
            fontweight="bold",
        )
        ax.axis("off")
    fig.suptitle("INT8 predictions for the 10-class test set (56 x 56)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sample_predictions_grid.png")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device, flush=True)
    classes_meta, data = load_splits()

    tx_np, ty_np, _ = data["train"]
    vx_np, vy_np, _ = data["val"]
    ex_np, ey_np, e_recs = data["test"]

    # Move all 56x56 uint8 tensors directly to GPU (~50 MB VRAM!)
    tx_gpu = torch.from_numpy(tx_np).permute(0, 3, 1, 2).to(device)  # (N, 3, 56, 56) uint8
    vx_gpu = torch.from_numpy(vx_np).permute(0, 3, 1, 2).to(device)
    ex_gpu = torch.from_numpy(ex_np).permute(0, 3, 1, 2).to(device)
    ty_gpu = torch.from_numpy(ty_np).to(device)

    # Pre-group train indices per class for clean balanced batch sampling
    cls_indices = [np.where(ty_np == c)[0] for c in range(NUM_CLASSES)]
    cls_counts = np.array([len(ix) for ix in cls_indices], dtype=np.float64)
    # Smooth balanced class sampling probabilities: p_c proportional to n_c^0.22
    cls_probs = np.power(cls_counts, 0.22)
    cls_probs /= cls_probs.sum()
    print("Sampling probabilities per class:", {classes_meta[i]["class_name"]: round(float(cls_probs[i]), 3) for i in range(NUM_CLASSES)}, flush=True)

    # Calibration subset (128 balanced training images)
    rng_cal = np.random.default_rng(42)
    cal_ids = []
    for c in range(NUM_CLASSES):
        take = rng_cal.choice(cls_indices[c], size=14, replace=len(cls_indices[c]) < 14)
        cal_ids.extend(take.tolist())
    calib_x = tx_gpu[cal_ids].float()

    recipes = [
        (2026, True, 90, 0.25),   # cosine head + mixup
        (2027, False, 90, 0.20),  # linear head + mixup
    ]

    best_overall_score = -1.0
    best_model = None
    best_history = []
    best_tag = ""

    t_start = time.time()
    for seed, use_cosine, epochs, mixup_alpha in recipes:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        net = NaiSortNet(NUM_CLASSES, cosine=use_cosine).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

        steps_per_epoch = 45
        batch_size = 64
        hist = []
        recipe_best_sc = -1.0
        recipe_best_model = None

        for ep in range(1, epochs + 1):
            net.train()
            for _ in range(steps_per_epoch):
                chosen_cls = rng.choice(NUM_CLASSES, size=batch_size, p=cls_probs)
                batch_ids = [int(rng.choice(cls_indices[c])) for c in chosen_cls]
                bx = gpu_augment(tx_gpu[batch_ids].float())
                by = ty_gpu[batch_ids]

                lam = 1.0
                if mixup_alpha > 0 and rng.random() < 0.35:
                    lam = float(rng.beta(mixup_alpha, mixup_alpha))
                    perm = torch.randperm(batch_size, device=device)
                    bx = lam * bx + (1.0 - lam) * bx[perm]
                    by2 = by[perm]
                else:
                    by2 = by

                logits = net(bx)
                loss = F.cross_entropy(logits, by, label_smoothing=0.04)
                if lam < 1.0:
                    loss = lam * loss + (1.0 - lam) * F.cross_entropy(logits, by2, label_smoothing=0.04)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

            if ep % 3 == 0 or ep == epochs:
                qmodel = quantize_model(net, calib_x)
                vpreds = int8_forward_gpu(vx_gpu, qmodel).argmax(1).cpu().numpy()
                ov, ma, _ = compute_metrics(vpreds, vy_np)
                sc = 0.55 * ov + 0.45 * ma
                hist.append({"step": ep, "val_overall": ov, "val_macro": ma})
                if sc > recipe_best_sc:
                    recipe_best_sc = sc
                    recipe_best_model = qmodel
                if ep % 15 == 0 or ep == epochs:
                    print(
                        f"seed={seed} cosine={use_cosine} ep={ep:3d}/{epochs} | "
                        f"INT8 val_overall={ov*100:.2f}% val_macro={ma*100:.2f}%",
                        flush=True,
                    )

        print(f"--> Finished recipe seed={seed} best_score={recipe_best_sc:.4f}", flush=True)
        if recipe_best_sc > best_overall_score:
            best_overall_score = recipe_best_sc
            best_model = recipe_best_model
            best_history = hist
            best_tag = f"seed={seed}_cosine={use_cosine}"

    print(f"Training done in {time.time()-t_start:.1f}s. Best recipe: {best_tag}", flush=True)

    # Ridge refit of FC head on quantized features
    best_model = refit_fc_head(best_model, tx_gpu, ty_np, vx_gpu, vy_np)

    # Evaluate on held-out independent test set (GPU INT8 simulation)
    test_logits_gpu = int8_forward_gpu(ex_gpu, best_model).cpu().numpy()
    test_preds = test_logits_gpu.argmax(1)
    test_ov, test_ma, test_per_cls = compute_metrics(test_preds, ey_np)

    # Verify 100% bit-exact pure-integer match on 10 sample test images (1 per class) and save golden vectors!
    golden_dir = OUT_DIR / "golden_vectors"
    golden_dir.mkdir(parents=True, exist_ok=True)
    golden_manifest = []
    bit_exact_ok = 0
    for c in range(NUM_CLASSES):
        idxs = np.where(ey_np == c)[0]
        correct_idxs = [i for i in idxs if test_preds[i] == c]
        pick = int(correct_idxs[0] if correct_idxs else idxs[0])
        scores_i32, dumps = exact_int64_forward_single(ex_np[pick], best_model)
        gpu_i32 = np.round(test_logits_gpu[pick]).astype(np.int32)
        if np.array_equal(scores_i32, gpu_i32):
            bit_exact_ok += 1
        else:
            print(f"  WARN mismatch on class {c}: max diff={np.abs(scores_i32 - gpu_i32).max()}", flush=True)
        # Export 56x56x3 image as hex .mem (channel-last R,G,B per pixel, 0..127)
        mem_path = golden_dir / f"sample_cls{c}_{classes_meta[c]['class_name']}.mem"
        with open(mem_path, "w", encoding="ascii") as f:
            for val in ex_np[pick].flatten():
                f.write(f"{int(val) & 0xFF:02x}\n")
        order = np.argsort(scores_i32)[::-1]
        golden_manifest.append({
            "class_id": c,
            "class_name": classes_meta[c]["class_name"],
            "cn_name": classes_meta[c]["cn_name"],
            "plc_lane": classes_meta[c]["plc_lane"],
            "plc_lane_id": LANE_MAP[classes_meta[c]["plc_lane"]][0],
            "sample_id": e_recs[pick]["sample_id"],
            "image_rel_path": e_recs[pick]["rel_path"],
            "mem_file": mem_path.name,
            "expected_pred": int(order[0]),
            "expected_top1_score": int(scores_i32[order[0]]),
            "expected_top2_score": int(scores_i32[order[1]]),
            "expected_margin": int(scores_i32[order[0]] - scores_i32[order[1]]),
            "expected_scores": [int(v) for v in scores_i32],
        })

    print(f"Pure-integer bit-exact verification: {bit_exact_ok}/{NUM_CLASSES} exact match!", flush=True)

    # Compute 4-lane industrial PLC sorting accuracy
    cls_to_lane = [LANE_MAP[m["plc_lane"]][0] for m in classes_meta]
    lane_targets = np.array([cls_to_lane[y] for y in ey_np])
    lane_preds = np.array([cls_to_lane[p] for p in test_preds])
    lane_ov, lane_ma, lane_per = compute_metrics(lane_preds, lane_targets, num_classes=4)

    # Save weights, mem files, configs, reports, plots
    np.savez_compressed(OUT_DIR / "integer_model.npz", **best_model)
    export_mem_files(best_model, OUT_DIR / "mem")
    (golden_dir / "golden_manifest.json").write_text(
        json.dumps(golden_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total_weights = sum(best_model[k].size for k in ("w0", "w1", "w2", "w3", "wf"))
    total_biases = sum(best_model[k].size for k in ("b0", "b1", "b2", "b3", "bf"))
    total_bytes = total_weights + total_biases * 4

    report = {
        "model_name": "NaiSortNet10-INT8",
        "input_shape": [IMG_SIZE, IMG_SIZE, 3],
        "conv_channels": list(WIDTHS),
        "shifts": list(SHIFTS),
        "num_classes": NUM_CLASSES,
        "total_weights": int(total_weights),
        "total_biases": int(total_biases),
        "quantized_rom_bytes": int(total_bytes),
        "best_recipe": best_tag,
        "bit_exact_verified": f"{bit_exact_ok}/{NUM_CLASSES}",
        "test_10cls_overall_acc": round(test_ov * 100, 2),
        "test_10cls_macro_acc": round(test_ma * 100, 2),
        "test_4lane_plc_overall_acc": round(lane_ov * 100, 2),
        "test_4lane_plc_macro_acc": round(lane_ma * 100, 2),
        "per_class_test": [
            {
                "class_id": i,
                "class_name": classes_meta[i]["class_name"],
                "cn_name": classes_meta[i]["cn_name"],
                "plc_lane": classes_meta[i]["plc_lane"],
                "test_count": int((ey_np == i).sum()),
                "correct": int(((ey_np == i) & (test_preds == i)).sum()),
                "accuracy_pct": round(test_per_cls[i] * 100, 2),
            }
            for i in range(NUM_CLASSES)
        ],
        "per_lane_test": [
            {
                "lane_id": lid,
                "lane_name": [v[1] for v in LANE_MAP.values() if v[0] == lid][0],
                "test_count": int((lane_targets == lid).sum()),
                "correct": int(((lane_targets == lid) & (lane_preds == lid)).sum()),
                "accuracy_pct": round(lane_per[lid] * 100, 2),
            }
            for lid in range(4)
        ],
    }
    (OUT_DIR / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "classes_10.json").write_text(
        json.dumps(classes_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_reports(classes_meta, best_history, test_preds, ey_np, test_logits_gpu, ex_np, e_recs)

    print("\n=== FINAL 10-CLASS INT8 EVALUATION ===")
    print(f"Quantized ROM size: {total_bytes/1024:.2f} KiB ({total_weights} int8 weights + {total_biases} int32 biases)")
    print(f"10-Class Test Overall Acc: {test_ov*100:.2f}% | Macro Acc: {test_ma*100:.2f}%")
    print(f"4-Lane PLC Sorting Acc   : {lane_ov*100:.2f}% | Macro Acc: {lane_ma*100:.2f}%")
    for item in report["per_class_test"]:
        print(
            f"  [{item['class_id']}] {item['class_name']:14s} ({item['cn_name']:6s}): "
            f"{item['correct']:3d}/{item['test_count']:3d} ({item['accuracy_pct']:5.1f}%)"
        )


if __name__ == "__main__":
    main()
