import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
from torch import nn
from torch.nn import functional as F
import torchvision.models as tv_models

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "dataset" / "splits_10cls"
CACHE_PATH = SPLITS_DIR / "cached_56x56_rgb565.npz"
OUT_DIR = ROOT / "model" / "cnn10_int8_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 56
NUM_CLASSES = 10
WIDTHS = (16, 32, 48, 64)
SHIFTS = (6, 7, 8, 8)
REJECT_CLS = 9


def rgb565_to_ch7(pixels: np.ndarray) -> np.ndarray:
    r = (pixels >> 11) & 31
    g = (pixels >> 5) & 63
    b = pixels & 31
    return np.stack([(r << 2) | (r >> 3), (g << 1) | (g >> 5), (b << 2) | (b >> 3)], axis=-1).astype(np.uint8)


def load_cached():
    classes_meta = json.loads((SPLITS_DIR / "classes_10.json").read_text("utf-8"))
    records = json.loads((SPLITS_DIR / "splits_10cls.json").read_text("utf-8"))
    recs_by_sp = {"train": [], "val": [], "test": []}
    for r in records:
        recs_by_sp[r["split"]].append(r)
    z = np.load(CACHE_PATH)
    data = {}
    for sp in ("train", "val", "test"):
        px16 = z[f"{sp}_px16"]
        data[sp] = (rgb565_to_ch7(px16), px16, z[f"{sp}_y"], recs_by_sp[sp])
    return classes_meta, data


def gpu_augment(x: torch.Tensor, strong=True) -> torch.Tensor:
    n = x.shape[0]
    dev = x.device
    ang_lim = 0.28 if strong else 0.16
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

    gain = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.85, 1.15)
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


def fake_quant_ste(t: torch.Tensor, scale: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
    q = torch.clamp(torch.round(t / scale), qmin, qmax) * scale
    return t + (q - t).detach()


class NaiSortNetQAT(nn.Module):
    def __init__(self, widths=WIDTHS, num_classes=NUM_CLASSES, cosine=True):
        super().__init__()
        self.widths = tuple(widths)
        self.cosine = cosine
        self.qat_enabled = False
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        cin = 3
        for cout in self.widths:
            self.convs.append(nn.Conv2d(cin, cout, 3, stride=1, padding=0, bias=False))
            self.norms.append(nn.BatchNorm2d(cout))
            cin = cout
        self.head = nn.Linear(self.widths[-1] * 9, num_classes, bias=not cosine)

    def features(self, x):
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if self.qat_enabled:
                # Per-output-channel INT8 weight fake-quant + 7-bit unsigned activation fake-quant (0..127)
                w = conv.weight
                w_scale = w.detach().abs().flatten(1).amax(1).clamp_min(1e-6).view(-1, 1, 1, 1) / 126.0
                w_q = fake_quant_ste(w, w_scale, -127, 127)
                y = F.relu(norm(F.conv2d(x, w_q, None, stride=1, padding=0)))
                a_max = y.detach().transpose(0, 1).flatten(1).quantile(0.998, dim=1).clamp_min(0.1).view(1, -1, 1, 1)
                a_scale = a_max / 127.0
                x = fake_quant_ste(y, a_scale, 0, 127)
            else:
                x = F.relu(norm(conv(x)))
            if i < 3:
                x = F.max_pool2d(x, 2)
        return x.flatten(1)

    def forward(self, x):
        feat = F.dropout(self.features(x / 127.0), p=0.18, training=self.training)
        w = self.head.weight
        if self.qat_enabled:
            w_norm = F.normalize(w, dim=1) if self.cosine else w
            ws = w_norm.detach().abs().max().clamp_min(1e-6) / 126.0
            wq = fake_quant_ste(w_norm, ws, -127, 127)
            if self.cosine:
                return 16.0 * F.linear(F.normalize(feat, dim=1), wq)
            return F.linear(feat, wq, self.head.bias)
        if self.cosine:
            return 16.0 * F.linear(F.normalize(feat, dim=1), F.normalize(w, dim=1))
        return self.head(feat)


def compute_metrics(preds: np.ndarray, targets: np.ndarray, num_classes=NUM_CLASSES):
    overall = float((preds == targets).mean())
    per_cls = []
    for c in range(num_classes):
        m = targets == c
        per_cls.append(float((preds[m] == c).mean()) if m.sum() > 0 else 0.0)
    return overall, float(np.mean(per_cls)), per_cls


def train_resnet34_teacher(tx_gpu, ty_gpu, vx_gpu, vy_np, ex_gpu, ey_np, cls_indices, cls_probs, device):
    print("--- Training ResNet34 Teacher ---", flush=True)
    t0 = time.time()
    teacher = tv_models.resnet34(weights=tv_models.ResNet34_Weights.DEFAULT)
    teacher.fc = nn.Linear(teacher.fc.in_features, NUM_CLASSES)
    teacher = teacher.to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def prep(x127):
        x = F.interpolate(x127 / 127.0, size=(112, 112), mode="bilinear", align_corners=False)
        return (x - mean) / std

    opt = torch.optim.AdamW(teacher.parameters(), lr=2.8e-4, weight_decay=1.2e-2)
    epochs = 24
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(340)
    best_sc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        teacher.train()
        for _ in range(55):
            chosen_cls = rng.choice(NUM_CLASSES, size=64, p=cls_probs)
            ids = [int(rng.choice(cls_indices[c])) for c in chosen_cls]
            bx = gpu_augment(tx_gpu[ids].float(), strong=True)
            by = ty_gpu[ids]
            loss = F.cross_entropy(teacher(prep(bx)), by, label_smoothing=0.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep in (8, 16, 20, epochs):
            teacher.eval()
            with torch.no_grad():
                vpreds = np.concatenate([
                    teacher(prep(vx_gpu[i:i + 128].float())).argmax(1).cpu().numpy()
                    for i in range(0, len(vx_gpu), 128)
                ])
            ov, ma, per = compute_metrics(vpreds, vy_np)
            sc = 0.50 * ov + 0.35 * ma + 0.15 * per[REJECT_CLS]
            print(
                f"  ResNet34 ep={ep:2d}/{epochs} | val_ov={ov*100:.2f}% val_macro={ma*100:.2f}% reject={per[REJECT_CLS]*100:.1f}%",
                flush=True,
            )
            if sc > best_sc:
                best_sc = sc
                best_state = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}

    teacher.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    teacher.eval()
    with torch.no_grad():
        epreds = np.concatenate([
            teacher(prep(ex_gpu[i:i + 128].float())).argmax(1).cpu().numpy()
            for i in range(0, len(ex_gpu), 128)
        ])
    t_ov, t_ma, t_per = compute_metrics(epreds, ey_np)
    print(
        f"--> ResNet34 Teacher done in {time.time()-t0:.1f}s | "
        f"test_ov={t_ov*100:.2f}% test_macro={t_ma*100:.2f}% reject={t_per[REJECT_CLS]*100:.1f}%",
        flush=True,
    )
    return teacher, prep, {"test_overall": round(t_ov * 100, 2), "test_macro": round(t_ma * 100, 2), "reject_recall": round(t_per[REJECT_CLS] * 100, 2)}


@torch.no_grad()
def quantize_model(net: NaiSortNetQAT, calib_x: torch.Tensor, shifts=SHIFTS):
    net.eval()
    old_qat = net.qat_enabled
    net.qat_enabled = False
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
    model["bf"] = np.zeros(NUM_CLASSES, dtype=np.int32) if (net.cosine or net.head.bias is None) else (net.head.bias * unit).round().to(torch.int32).cpu().numpy()
    net.qat_enabled = old_qat
    return model


@torch.no_grad()
def int8_forward_gpu(x_u8: torch.Tensor, model: dict, return_feat=False):
    dev = x_u8.device
    x = x_u8.float()
    for i, shift in enumerate(model["shifts"].tolist()):
        w = torch.from_numpy(model[f"w{i}"]).to(dev).float()
        b = torch.from_numpy(model[f"b{i}"]).to(dev).float()
        x = torch.floor(F.conv2d(x, w, b, stride=1, padding=0) / float(2 ** shift)).clamp(0.0, 127.0)
        if i < 3:
            x = F.max_pool2d(x, 2)
    feat = x.flatten(1)
    if return_feat:
        return feat
    return F.linear(feat, torch.from_numpy(model["wf"]).to(dev).float(), torch.from_numpy(model["bf"]).to(dev).float())


@torch.no_grad()
def refit_fc_head_balanced(model, tx_gpu, ty_np, vx_gpu, vy_np):
    feats = [int8_forward_gpu(tx_gpu[i:i + 256], model, return_feat=True).cpu().double() for i in range(0, len(tx_gpu), 256)]
    X = torch.cat(feats, dim=0)
    y = torch.from_numpy(ty_np)
    vfeat = int8_forward_gpu(vx_gpu, model, return_feat=True).cpu().float()

    base_ov, base_ma, base_per = compute_metrics(int8_forward_gpu(vx_gpu, model).argmax(1).cpu().numpy(), vy_np)
    best_sc = 0.48 * base_ov + 0.37 * base_ma + 0.15 * base_per[REJECT_CLS]
    best_model = dict(model)

    counts = np.bincount(ty_np, minlength=NUM_CLASSES).astype(np.float64)
    for exp_w in (0.65, 0.78, 0.88):
        cls_w = 1.0 / np.power(np.maximum(counts, 1.0), exp_w)
        cls_w[REJECT_CLS] *= 1.35  # Emphasize catching foreign objects
        w = torch.from_numpy(cls_w[ty_np])
        w = w / w.sum()
        mean = (w[:, None] * X).sum(0)
        Xc = X - mean
        cov = (Xc * w[:, None]).T @ Xc
        var = cov.diag().mean().clamp_min(1e-6) * torch.eye(X.shape[1], dtype=torch.float64)
        onehot = F.one_hot(y, NUM_CLASSES).double()
        cls_prior = (w[:, None] * onehot).sum(0)
        rhs = (Xc * w[:, None]).T @ (onehot - cls_prior)
        for lam in (0.1, 0.5, 2.0, 8.0):
            W = torch.linalg.solve(cov + lam * var, rhs)
            b = cls_prior - mean @ W
            scale = 126.0 / W.abs().max().clamp_min(1e-8)
            wf = (W.T * scale).round().clamp(-127, 127).to(torch.int8)
            bf = (b * scale).round().to(torch.int32)
            preds = F.linear(vfeat, wf.float(), bf.float()).argmax(1).numpy()
            ov, ma, per = compute_metrics(preds, vy_np)
            sc = 0.48 * ov + 0.37 * ma + 0.15 * per[REJECT_CLS]
            if sc > best_sc:
                best_sc = sc
                best_model = dict(model, wf=wf.numpy(), bf=bf.numpy())
                print(
                    f"  [refit exp={exp_w} lam={lam}] val_ov={ov*100:.2f}% val_macro={ma*100:.2f}% reject={per[REJECT_CLS]*100:.1f}%",
                    flush=True,
                )
    return best_model


def write_packed_mem(path: Path, rows: np.ndarray, bits: int):
    rows = np.asarray(rows).reshape(len(rows), -1)
    mask = (1 << bits) - 1
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in rows:
            f.write("".join(f"{int(v) & mask:0{bits // 4}x}" for v in row[::-1]) + "\n")


def export_npu_top_mem(model: dict, mem_dir: Path):
    mem_dir.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        w = model[f"w{i}"].astype(np.int8)
        cout, cin, kh, kw = w.shape
        write_packed_mem(mem_dir / f"conv{i}_weights.mem", w.reshape(cout, cin * kh * kw).T, 8)
        write_packed_mem(mem_dir / f"conv{i}_bias.mem", model[f"b{i}"].astype(np.int32).reshape(1, -1), 32)
    write_packed_mem(mem_dir / "fc_weights.mem", model["wf"].astype(np.int8).T, 8)
    write_packed_mem(mem_dir / "fc_bias.mem", model["bf"].astype(np.int32).reshape(1, -1), 32)


def exact_npu_integer_forward(px16: np.ndarray, model: dict) -> np.ndarray:
    x = rgb565_to_ch7(px16).transpose(2, 0, 1).astype(np.int32)
    for i, shift in enumerate(model["shifts"].tolist()):
        w = model[f"w{i}"].astype(np.int32)
        b = model[f"b{i}"].astype(np.int32)
        windows = sliding_window_view(x, (3, 3), axis=(1, 2))
        sums = np.einsum("cyxij,ocij->oyx", windows, w, dtype=np.int32, optimize=False)
        x = ((sums + b[:, None, None]) >> int(shift)).clip(0, 127).astype(np.int32)
        if i < 3:
            half = x.shape[1] // 2
            x = x[:, : 2 * half, : 2 * half].reshape(len(x), half, 2, half, 2).max(axis=(2, 4))
    return (model["wf"].astype(np.int32) @ x.ravel().astype(np.int32) + model["bf"].astype(np.int32)).astype(np.int32)


def analyze_margin_rejection(val_scores, vy, test_scores, ey):
    """Find optimal FPGA hardware MARGIN_TH on val set and evaluate on test set."""
    def eval_th(scores, y, th):
        order = np.argsort(scores, axis=1)[:, ::-1]
        top1 = order[:, 0]
        margins = scores[np.arange(len(scores)), order[:, 0]] - scores[np.arange(len(scores)), order[:, 1]]
        # FPGA hardware comparator: if margin < th -> force class 9 (reject lane!)
        eff_pred = np.where(margins < th, REJECT_CLS, top1)
        prod_mask = eff_pred != REJECT_CLS
        prod_precision = float((eff_pred[prod_mask] == y[prod_mask]).mean()) if prod_mask.sum() > 0 else 1.0
        true_prod_mask = y != REJECT_CLS
        prod_coverage = float(prod_mask[true_prod_mask].mean())
        reject_recall = float((eff_pred[y == REJECT_CLS] == REJECT_CLS).mean())
        overall_acc = float((eff_pred == y).mean())
        return {
            "th": int(th),
            "prod_precision": prod_precision,
            "prod_coverage": prod_coverage,
            "reject_recall": reject_recall,
            "overall_acc": overall_acc,
        }

    # Sweep thresholds based on validation margin percentiles
    v_ord = np.argsort(val_scores, axis=1)[:, ::-1]
    v_margins = val_scores[np.arange(len(val_scores)), v_ord[:, 0]] - val_scores[np.arange(len(val_scores)), v_ord[:, 1]]
    max_th = int(np.percentile(v_margins, 65))
    ths = sorted(set([0] + [int(round(x / 500) * 500) for x in np.linspace(0, max_th, 25)]))

    val_curve = [eval_th(val_scores, vy, th) for th in ths]
    test_curve = [eval_th(test_scores, ey, th) for th in ths]

    # Pick recommended hardware threshold: first th where val prod_precision >= 0.935 while prod_coverage >= 0.72
    best_th = 0
    for r in val_curve:
        if r["prod_precision"] >= 0.935 and r["prod_coverage"] >= 0.72:
            best_th = r["th"]
            break
    if best_th == 0:
        # Fallback: maximize prod_precision + 0.5*reject_recall + 0.4*prod_coverage
        best_th = max(val_curve, key=lambda r: r["prod_precision"] + 0.5 * r["reject_recall"] + 0.4 * r["prod_coverage"])["th"]

    best_test = eval_th(test_scores, ey, best_th)
    return best_th, best_test, test_curve


def plot_all(classes_meta, history, test_preds, ey_np, test_scores, ex_np, margin_th, margin_curve, comparison):
    cn_names = [m["class_name"].replace("_", " ").title() for m in classes_meta]

    # 1. Training curves (showing Float KD phase + QAT phase)
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=240)
    steps = [h["step"] for h in history]
    ax.plot(steps, [h["val_ov"] * 100 for h in history], label="INT8 validation accuracy (%)", color="#1f77b4", lw=2.2)
    ax.plot(steps, [h["val_ma"] * 100 for h in history], label="INT8 validation macro recall (10 classes, %)", color="#ff7f0e", lw=2.2, ls="--")
    ax.plot(steps, [h["val_rej"] * 100 for h in history], label="INT8 validation foreign-object recall (%)", color="#2a9d8f", lw=2.0, ls="-.")
    ax.axvline(150, color="#e63946", ls=":", lw=1.6, label="QAT starts (epoch 150)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy / recall (%)")
    ax.set_title("V3 FPGA CNN training (ResNet34 distillation and QAT)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8)
    ax.set_ylim(0, 104)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves_v3.png")
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int32)
    for t, p in zip(ey_np, test_preds):
        cm[t, p] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=240)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1.0)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(cn_names, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(cn_names, fontsize=10)
    ax.set_xlabel("V3 predicted class (FPGA INT8)")
    ax.set_ylabel("Ground truth")
    ax.set_title("V3 10-class test set (ResNet34 distillation and QAT)")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            cnt = cm[i, j]
            pct = cm_norm[i, j] * 100
            txt = f"{pct:.0f}%\n({cnt})" if cnt > 0 else "0"
            ax.text(j, i, txt, ha="center", va="center", color="white" if cm_norm[i, j] > 0.52 else "#222", fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall by row")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_v3.png")
    plt.close(fig)

    # 3. FPGA Margin Rejection Trade-off Curve
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=240)
    ths = [r["th"] for r in margin_curve]
    ax.plot(ths, [r["prod_precision"] * 100 for r in margin_curve], marker="o", ms=3.5, lw=2.3, color="#1d3557", label="Precision across nine product lanes (%)")
    ax.plot(ths, [r["reject_recall"] * 100 for r in margin_curve], marker="s", ms=3.5, lw=2.2, color="#2a9d8f", label="Foreign-object recall (%)")
    ax.plot(ths, [r["prod_coverage"] * 100 for r in margin_curve], marker="^", ms=3.5, lw=2.0, ls="--", color="#e76f51", label="Product pass-through rate (%)")
    ax.axvline(margin_th, color="#e63946", ls=":", lw=2.0, label=f"Selected threshold MARGIN_TH = {margin_th}")
    ax.set_xlabel("Hardware margin threshold (top 1 minus top 2)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("FPGA rejection threshold trade-off (fpga_plc_bridge.v)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.8)
    ax.set_ylim(45, 102)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fpga_margin_rejection_curve.png")
    plt.close(fig)

    # 4. Ablation comparison V1 vs V2 vs V3 vs ResNet34
    fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=240)
    labels = [c["label"] for c in comparison]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, [c["test_overall"] for c in comparison], width=w, label="Overall accuracy (10 classes, %)", color="#264653")
    b2 = ax.bar(x, [c["test_macro"] for c in comparison], width=w, label="Macro recall (10 classes, %)", color="#2a9d8f")
    b3 = ax.bar(x + w, [c["reject_recall"] for c in comparison], width=w, label="Foreign-object recall (%)", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 110)
    ax.set_title("V1 to V3 comparison (51.7 KiB INT8 models)")
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_v1_v2_v3.png")
    plt.close(fig)

    # 5. Sample predictions grid
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 6.4), dpi=220)
    for c in range(NUM_CLASSES):
        ax = axes[c // 5, c % 5]
        idxs = np.where(ey_np == c)[0]
        ok_idxs = [i for i in idxs if test_preds[i] == c]
        pick = ok_idxs[0] if ok_idxs else idxs[0]
        img_disp = (ex_np[pick].astype(np.uint16) * 2).clip(0, 255).astype(np.uint8)
        pred_c = int(test_preds[pick])
        s = test_scores[pick]
        order = np.argsort(s)[::-1]
        margin = int(s[order[0]] - s[order[1]])
        ax.imshow(img_disp)
        ax.set_title(
            f"True: {cn_names[c]} / Pred: {cn_names[pred_c]}\nMargin = {margin}",
            fontsize=9.2,
            color="#1b7a3d" if pred_c == c else "#c1121f",
            fontweight="bold",
            pad=6,
        )
        ax.axis("off")
    fig.suptitle("V3 INT8 predictions for the 10-class test set (56 x 56 RGB565)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.03, wspace=0.14, hspace=0.34)
    fig.savefig(OUT_DIR / "sample_predictions_v3.png")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes_meta, data = load_cached()
    tx_np, _, ty_np, _ = data["train"]
    vx_np, _, vy_np, _ = data["val"]
    ex_np, ex_px16, ey_np, e_recs = data["test"]

    tx_gpu = torch.from_numpy(tx_np).permute(0, 3, 1, 2).to(device)
    vx_gpu = torch.from_numpy(vx_np).permute(0, 3, 1, 2).to(device)
    ex_gpu = torch.from_numpy(ex_np).permute(0, 3, 1, 2).to(device)
    ty_gpu = torch.from_numpy(ty_np).to(device)

    cls_indices = [np.where(ty_np == c)[0] for c in range(NUM_CLASSES)]
    cls_counts = np.array([len(ix) for ix in cls_indices], dtype=np.float64)
    # Boost sampling for non_target (foreign objects) + mid/small classes!
    cls_probs = np.power(cls_counts, 0.28)
    cls_probs[REJECT_CLS] *= 1.45  # Extra focus on foreign objects / hard negatives
    cls_probs[3] *= 1.15           # naidan
    cls_probs[4] *= 1.20           # naishu
    cls_probs /= cls_probs.sum()

    # Class weights for CE loss (boost non_target & rare classes gently)
    ce_weights = torch.ones(NUM_CLASSES, device=device)
    ce_weights[REJECT_CLS] = 1.35
    ce_weights[2] = 1.20
    ce_weights[7] = 1.20
    ce_weights[8] = 1.20

    rng_cal = np.random.default_rng(42)
    cal_ids = []
    for c in range(NUM_CLASSES):
        cal_ids.extend(rng_cal.choice(cls_indices[c], size=16, replace=len(cls_indices[c]) < 16).tolist())
    calib_x = tx_gpu[cal_ids].float()

    # 1. Train ResNet34 Teacher
    teacher, prep_fn, teacher_res = train_resnet34_teacher(
        tx_gpu, ty_gpu, vx_gpu, vy_np, ex_gpu, ey_np, cls_indices, cls_probs, device
    )

    # 2. Train V3 Student: 150 epochs Float KD + 35 epochs STE QAT!
    print("\n--- Training V3 FPGA Student (150ep ResNet34 KD + 35ep STE QAT) ---", flush=True)
    t0 = time.time()
    torch.manual_seed(2028)
    np.random.seed(2028)
    rng = np.random.default_rng(2028)

    net = NaiSortNetQAT(WIDTHS, NUM_CLASSES, cosine=True).to(device)
    total_epochs = 185
    qat_start = 151
    opt = torch.optim.AdamW(net.parameters(), lr=2.3e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=4e-5)

    steps_per_epoch = 60
    batch_size = 64
    T_kd = 3.5
    alpha_kd = 0.55

    history = []
    best_sc = -1.0
    best_qmodel = None

    for ep in range(1, total_epochs + 1):
        if ep == qat_start:
            net.qat_enabled = True
            print("  >>> Entering STE Quantization-Aware Training (QAT) phase <<<", flush=True)
        net.train()
        for _ in range(steps_per_epoch):
            chosen_cls = rng.choice(NUM_CLASSES, size=batch_size, p=cls_probs)
            ids = [int(rng.choice(cls_indices[c])) for c in chosen_cls]
            bx = gpu_augment(tx_gpu[ids].float(), strong=(ep < qat_start))
            by = ty_gpu[ids]

            with torch.no_grad():
                t_logits = teacher(prep_fn(bx))

            s_logits = net(bx)
            ce_loss = F.cross_entropy(s_logits, by, weight=ce_weights, label_smoothing=0.03)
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

        if ep % 5 == 0 or ep == total_epochs:
            qm = quantize_model(net, calib_x, SHIFTS)
            vpreds = int8_forward_gpu(vx_gpu, qm).argmax(1).cpu().numpy()
            ov, ma, per = compute_metrics(vpreds, vy_np)
            sc = 0.48 * ov + 0.37 * ma + 0.15 * per[REJECT_CLS]
            history.append({"step": ep, "val_ov": ov, "val_ma": ma, "val_rej": per[REJECT_CLS]})
            if sc > best_sc:
                best_sc = sc
                best_qmodel = qm
            if ep % 25 == 0 or ep == qat_start or ep == total_epochs:
                print(
                    f"  V3 ep={ep:3d}/{total_epochs} (QAT={net.qat_enabled}) | "
                    f"INT8 val_ov={ov*100:.2f}% val_macro={ma*100:.2f}% reject={per[REJECT_CLS]*100:.1f}%",
                    flush=True,
                )

    best_qmodel = refit_fc_head_balanced(best_qmodel, tx_gpu, ty_np, vx_gpu, vy_np)
    print(f"--> V3 training done in {time.time()-t0:.1f}s", flush=True)

    # Evaluate on val & test
    val_scores = int8_forward_gpu(vx_gpu, best_qmodel).cpu().numpy()
    test_scores = int8_forward_gpu(ex_gpu, best_qmodel).cpu().numpy()
    test_preds = test_scores.argmax(1)
    test_ov, test_ma, test_per = compute_metrics(test_preds, ey_np)

    # Margin rejection analysis for fpga_plc_bridge.sv
    margin_th, margin_test_res, margin_curve = analyze_margin_rejection(val_scores, vy_np, test_scores, ey_np)

    # Bit-exact verification + golden RGB565 frames
    golden_dir = OUT_DIR / "golden_vectors"
    golden_dir.mkdir(parents=True, exist_ok=True)
    golden_manifest = []
    bit_exact = 0
    for c in range(NUM_CLASSES):
        idxs = np.where(ey_np == c)[0]
        ok_idxs = [i for i in idxs if test_preds[i] == c]
        pick = int(ok_idxs[0] if ok_idxs else idxs[0])
        scores_i32 = exact_npu_integer_forward(ex_px16[pick], best_qmodel)
        gpu_i32 = np.round(test_scores[pick]).astype(np.int32)
        if np.array_equal(scores_i32, gpu_i32):
            bit_exact += 1
        mem_path = golden_dir / f"frame_cls{c}_{classes_meta[c]['class_name']}.mem"
        with mem_path.open("w", encoding="ascii", newline="\n") as f:
            for pix in ex_px16[pick].reshape(-1):
                f.write(f"{int(pix) & 0xFFFF:04x}\n")
        order = np.argsort(scores_i32)[::-1]
        margin = int(scores_i32[order[0]] - scores_i32[order[1]])
        eff_lane = REJECT_CLS if margin < margin_th else int(order[0])
        golden_manifest.append({
            "class_id": c,
            "class_name": classes_meta[c]["class_name"],
            "cn_name": classes_meta[c]["cn_name"],
            "sample_id": e_recs[pick]["sample_id"],
            "image_rel_path": e_recs[pick]["rel_path"],
            "frame_mem": mem_path.name,
            "expected_pred": int(order[0]),
            "expected_margin": margin,
            "expected_plc_lane_with_reject": eff_lane,
            "low_conf_rejected": bool(margin < margin_th),
            "expected_scores": [int(v) for v in scores_i32],
        })

    np.savez_compressed(OUT_DIR / "integer_model.npz", **best_qmodel)
    export_npu_top_mem(best_qmodel, OUT_DIR / "mem")
    (golden_dir / "golden_manifest.json").write_text(json.dumps(golden_manifest, ensure_ascii=False, indent=2), "utf-8")

    comparison = [
        {"label": "V1 Scratch\n(51.7 KiB)", "test_overall": 80.48, "test_macro": 57.79, "reject_recall": 73.3},
        {"label": "V2 ResNet18 KD\n(51.7 KiB)", "test_overall": 86.25, "test_macro": 56.89, "reject_recall": 69.0},
        {"label": "V3 ResNet34 KD\n+ QAT (51.7 KiB)", "test_overall": round(test_ov * 100, 2), "test_macro": round(test_ma * 100, 2), "reject_recall": round(test_per[REJECT_CLS] * 100, 2)},
        {"label": "ResNet34 teacher\n(FP32 85MB)", "test_overall": teacher_res["test_overall"], "test_macro": teacher_res["test_macro"], "reject_recall": teacher_res["reject_recall"]},
    ]

    total_w = sum(best_qmodel[k].size for k in ("w0", "w1", "w2", "w3", "wf"))
    total_b = sum(best_qmodel[k].size for k in ("b0", "b1", "b2", "b3", "bf"))
    report = {
        "model_name": "NaiSortNet10-V3-QAT-INT8",
        "widths": list(WIDTHS),
        "shifts": list(SHIFTS),
        "num_classes": NUM_CLASSES,
        "quantized_rom_bytes": int(total_w + total_b * 4),
        "bit_exact_verified": f"{bit_exact}/{NUM_CLASSES}",
        "test_10cls_overall_acc": round(test_ov * 100, 2),
        "test_10cls_macro_acc": round(test_ma * 100, 2),
        "test_reject_recall": round(test_per[REJECT_CLS] * 100, 2),
        "recommended_fpga_margin_th": int(margin_th),
        "with_fpga_margin_rejection_test": {
            "product_9lane_precision_pct": round(margin_test_res["prod_precision"] * 100, 2),
            "product_pass_through_pct": round(margin_test_res["prod_coverage"] * 100, 2),
            "reject_lane_recall_pct": round(margin_test_res["reject_recall"] * 100, 2),
        },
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

    plot_all(classes_meta, history, test_preds, ey_np, test_scores, ex_np, margin_th, margin_curve, comparison)

    print("\n=== V3 FINAL SUMMARY ===")
    print(f"Bit-exact: {bit_exact}/{NUM_CLASSES} | ROM: {(total_w + total_b * 4)/1024:.2f} KiB")
    print(f"Test Overall: {test_ov*100:.2f}% | Test Macro: {test_ma*100:.2f}% | Foreign-Object Recall: {test_per[REJECT_CLS]*100:.2f}%")
    print(
        f"With FPGA MARGIN_TH={margin_th}: Product 9-Lane Precision={margin_test_res['prod_precision']*100:.2f}% | "
        f"Foreign-Object Intercept={margin_test_res['reject_recall']*100:.2f}% | "
        f"Normal Pass-through={margin_test_res['prod_coverage']*100:.2f}%"
    )
    for item in report["per_class_test"]:
        print(
            f"  [{item['class_id']}] {item['class_name']:14s} ({item['cn_name']:6s}): "
            f"{item['correct']:3d}/{item['test_count']:3d} ({item['accuracy_pct']:5.1f}%)"
        )


if __name__ == "__main__":
    main()
