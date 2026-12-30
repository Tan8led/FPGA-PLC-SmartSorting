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
SPLITS10_DIR = ROOT / "dataset" / "splits_10cls"
CACHE10_PATH = SPLITS10_DIR / "cached_56x56_rgb565.npz"
OUT_DIR = ROOT / "model" / "cnn5_int8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 56
WIDTHS = (16, 32, 48, 64)
SHIFTS = (6, 7, 8, 8)
NUM_CLASSES = 5
REJECT_CLS = 4

# Map selected 5 classes from 10-class cache: 0=nailong, 1=naiwa, 3=naidan, 4=naishu, 9=non_target
KEEP_OLD_IDS = [0, 1, 3, 4, 9]
OLD_TO_NEW = {old: new for new, old in enumerate(KEEP_OLD_IDS)}
CLASSES_5 = [
    {"class_id": 0, "class_name": "nailong", "cn_name": "Nailong", "plc_output": "Q0.1", "plc_lane": "lane1_nailong", "station_name": "S1 - Nailong"},
    {"class_id": 1, "class_name": "naiwa", "cn_name": "Naiwa", "plc_output": "Q0.2", "plc_lane": "lane2_naiwa", "station_name": "S2 - Naiwa"},
    {"class_id": 2, "class_name": "naidan", "cn_name": "Naidan", "plc_output": "Q0.3", "plc_lane": "lane3_naidan", "station_name": "S3 - Naidan"},
    {"class_id": 3, "class_name": "naishu", "cn_name": "Naishu", "plc_output": "Q0.4", "plc_lane": "lane4_naishu", "station_name": "S4 - Naishu"},
    {"class_id": 4, "class_name": "non_target", "cn_name": "Foreign object", "plc_output": "Q0.5", "plc_lane": "lane5_reject_review", "station_name": "S5 - Reject / manual review"},
]


def rgb565_to_ch7(pixels: np.ndarray) -> np.ndarray:
    r = (pixels >> 11) & 31
    g = (pixels >> 5) & 63
    b = pixels & 31
    return np.stack([(r << 2) | (r >> 3), (g << 1) | (g >> 5), (b << 2) | (b >> 3)], axis=-1).astype(np.uint8)


def load_5cls_from_cache():
    records10 = json.loads((SPLITS10_DIR / "splits_10cls.json").read_text("utf-8"))
    recs10_by_sp = {"train": [], "val": [], "test": []}
    for r in records10:
        recs10_by_sp[r["split"]].append(r)

    z = np.load(CACHE10_PATH)
    data = {}
    records5 = []
    for sp in ("train", "val", "test"):
        px16 = z[f"{sp}_px16"]
        y10 = z[f"{sp}_y"]
        mask = np.isin(y10, KEEP_OLD_IDS)
        px_f = px16[mask]
        y5 = np.array([OLD_TO_NEW[int(v)] for v in y10[mask]], dtype=np.int64)
        recs_f = []
        for r, keep in zip(recs10_by_sp[sp], mask):
            if keep:
                cid = OLD_TO_NEW[int(r["class_id"])]
                nr = dict(r)
                nr["class_id"] = cid
                nr["plc_lane"] = CLASSES_5[cid]["plc_lane"]
                nr["plc_output"] = CLASSES_5[cid]["plc_output"]
                nr["station_name"] = CLASSES_5[cid]["station_name"]
                recs_f.append(nr)
                records5.append(nr)
        data[sp] = (rgb565_to_ch7(px_f), px_f, y5, recs_f)

    # Save clean 5-class JSON label index
    (OUT_DIR / "splits_5cls.json").write_text(json.dumps(records5, ensure_ascii=False, indent=2), "utf-8")
    print(
        f"Loaded 5-class tensors | train={len(data['train'][2])} val={len(data['val'][2])} test={len(data['test'][2])}",
        flush=True,
    )
    return data


def gpu_augment(x: torch.Tensor, strong=True) -> torch.Tensor:
    n = x.shape[0]
    dev = x.device
    ang_lim = 0.28 if strong else 0.15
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
                x[idx, :, ey:ey + eh, ex:ex + ew] = float(torch.randint(96, 128, (1,)).item())
    return x.round()


def fake_quant_ste(t: torch.Tensor, scale: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
    q = torch.clamp(torch.round(t / scale), qmin, qmax) * scale
    return t + (q - t).detach()


class NaiSortNet5QAT(nn.Module):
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
                w = conv.weight
                ws = w.detach().abs().flatten(1).amax(1).clamp_min(1e-6).view(-1, 1, 1, 1) / 126.0
                wq = fake_quant_ste(w, ws, -127, 127)
                y = F.relu(norm(F.conv2d(x, wq, None, stride=1, padding=0)))
                amax = y.detach().transpose(0, 1).flatten(1).quantile(0.998, dim=1).clamp_min(0.1).view(1, -1, 1, 1)
                x = fake_quant_ste(y, amax / 127.0, 0, 127)
            else:
                x = F.relu(norm(conv(x)))
            if i < 3:
                x = F.max_pool2d(x, 2)
        return x.flatten(1)

    def forward(self, x):
        feat = F.dropout(self.features(x / 127.0), p=0.18, training=self.training)
        w = self.head.weight
        if self.qat_enabled:
            wn = F.normalize(w, dim=1) if self.cosine else w
            ws = wn.detach().abs().max().clamp_min(1e-6) / 126.0
            wq = fake_quant_ste(wn, ws, -127, 127)
            return 16.0 * F.linear(F.normalize(feat, dim=1), wq) if self.cosine else F.linear(feat, wq, self.head.bias)
        return 16.0 * F.linear(F.normalize(feat, dim=1), F.normalize(w, dim=1)) if self.cosine else self.head(feat)


def compute_metrics(preds: np.ndarray, targets: np.ndarray, num_classes=NUM_CLASSES):
    ov = float((preds == targets).mean())
    per = [float((preds[targets == c] == c).mean()) if (targets == c).sum() > 0 else 0.0 for c in range(num_classes)]
    return ov, float(np.mean(per)), per


def train_teacher(tx_gpu, ty_gpu, vx_gpu, vy_np, ex_gpu, ey_np, cls_indices, cls_probs, device):
    print("--- Training 5-Class ResNet34 Teacher ---", flush=True)
    t0 = time.time()
    teacher = tv_models.resnet34(weights=tv_models.ResNet34_Weights.DEFAULT)
    teacher.fc = nn.Linear(teacher.fc.in_features, NUM_CLASSES)
    teacher = teacher.to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def prep(x127):
        return (F.interpolate(x127 / 127.0, size=(112, 112), mode="bilinear", align_corners=False) - mean) / std

    opt = torch.optim.AdamW(teacher.parameters(), lr=2.8e-4, weight_decay=1.2e-2)
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(500)
    best_sc, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        teacher.train()
        for _ in range(55):
            chosen = rng.choice(NUM_CLASSES, size=64, p=cls_probs)
            ids = [int(rng.choice(cls_indices[c])) for c in chosen]
            bx = gpu_augment(tx_gpu[ids].float(), strong=True)
            loss = F.cross_entropy(teacher(prep(bx)), ty_gpu[ids], label_smoothing=0.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep in (6, 12, 16, epochs):
            teacher.eval()
            with torch.no_grad():
                vp = np.concatenate([teacher(prep(vx_gpu[i:i + 128].float())).argmax(1).cpu().numpy() for i in range(0, len(vx_gpu), 128)])
            ov, ma, _ = compute_metrics(vp, vy_np)
            sc = 0.55 * ov + 0.45 * ma
            print(f"  Teacher ep={ep:2d}/{epochs} | val_ov={ov*100:.2f}% val_macro={ma*100:.2f}%", flush=True)
            if sc > best_sc:
                best_sc = sc
                best_state = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}

    teacher.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    teacher.eval()
    with torch.no_grad():
        epreds = np.concatenate([teacher(prep(ex_gpu[i:i + 128].float())).argmax(1).cpu().numpy() for i in range(0, len(ex_gpu), 128)])
    t_ov, t_ma, t_per = compute_metrics(epreds, ey_np)
    print(f"--> ResNet34 5-Class Teacher done in {time.time()-t0:.1f}s | test_ov={t_ov*100:.2f}% test_macro={t_ma*100:.2f}%", flush=True)
    return teacher, prep, {"test_overall": round(t_ov * 100, 2), "test_macro": round(t_ma * 100, 2), "reject_recall": round(t_per[REJECT_CLS] * 100, 2)}


@torch.no_grad()
def quantize_model(net: NaiSortNet5QAT, calib_x: torch.Tensor):
    net.eval()
    old_qat = net.qat_enabled
    net.qat_enabled = False
    x = calib_x / 127.0
    scales = torch.full((3,), 127.0, device=x.device)
    model = {"shifts": np.array(SHIFTS, dtype=np.int32)}
    for i, (conv, norm, shift) in enumerate(zip(net.convs, net.norms, SHIFTS)):
        x = F.relu(norm(conv(x)))
        peak = torch.quantile(x[:, :, ::2, ::2].transpose(0, 1).flatten(1), 0.998, dim=1)
        gain = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        base = conv.weight * gain[:, None, None, None] * (2 ** shift) / scales[None, :, None, None]
        scales = torch.minimum(124.0 / peak.clamp_min(0.1), 126.0 / base.abs().flatten(1).amax(1).clamp_min(1e-8))
        model[f"w{i}"] = (base * scales[:, None, None, None]).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
        b_f = (norm.bias - gain * norm.running_mean) * scales * (2 ** shift)
        model[f"b{i}"] = (b_f + 2 ** (shift - 1)).round().to(torch.int32).cpu().numpy()
        if i < 3:
            x = F.max_pool2d(x, 2)
    hw = (F.normalize(net.head.weight, dim=1) if net.cosine else net.head.weight) / scales.repeat_interleave(9)[None, :]
    unit = 126.0 / hw.abs().max().clamp_min(1e-8)
    model["wf"] = (hw * unit).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
    model["bf"] = np.zeros(NUM_CLASSES, dtype=np.int32) if (net.cosine or net.head.bias is None) else (net.head.bias * unit).round().to(torch.int32).cpu().numpy()
    net.qat_enabled = old_qat
    return model


@torch.no_grad()
def int8_forward_gpu(x_u8: torch.Tensor, model: dict, return_feat=False):
    dev = x_u8.device
    x = x_u8.float()
    for i, shift in enumerate(model["shifts"].tolist()):
        x = torch.floor(
            F.conv2d(x, torch.from_numpy(model[f"w{i}"]).to(dev).float(), torch.from_numpy(model[f"b{i}"]).to(dev).float())
            / float(2 ** shift)
        ).clamp(0.0, 127.0)
        if i < 3:
            x = F.max_pool2d(x, 2)
    feat = x.flatten(1)
    if return_feat:
        return feat
    return F.linear(feat, torch.from_numpy(model["wf"]).to(dev).float(), torch.from_numpy(model["bf"]).to(dev).float())


@torch.no_grad()
def refit_head(model, tx_gpu, ty_np, vx_gpu, vy_np):
    X = torch.cat([int8_forward_gpu(tx_gpu[i:i + 256], model, return_feat=True).cpu().double() for i in range(0, len(tx_gpu), 256)], dim=0)
    y = torch.from_numpy(ty_np)
    vfeat = int8_forward_gpu(vx_gpu, model, return_feat=True).cpu().float()
    ov0, ma0, _ = compute_metrics(int8_forward_gpu(vx_gpu, model).argmax(1).cpu().numpy(), vy_np)
    best_sc = 0.55 * ov0 + 0.45 * ma0
    best_model = dict(model)
    counts = np.bincount(ty_np, minlength=NUM_CLASSES).astype(np.float64)
    for exp_w in (0.55, 0.70, 0.85):
        cls_w = 1.0 / np.power(np.maximum(counts, 1.0), exp_w)
        cls_w[REJECT_CLS] *= 1.15
        w = torch.from_numpy(cls_w[ty_np])
        w = w / w.sum()
        mean = (w[:, None] * X).sum(0)
        Xc = X - mean
        cov = (Xc * w[:, None]).T @ Xc
        var = cov.diag().mean().clamp_min(1e-6) * torch.eye(X.shape[1], dtype=torch.float64)
        onehot = F.one_hot(y, NUM_CLASSES).double()
        prior = (w[:, None] * onehot).sum(0)
        rhs = (Xc * w[:, None]).T @ (onehot - prior)
        for lam in (0.1, 0.5, 2.0, 8.0):
            W = torch.linalg.solve(cov + lam * var, rhs)
            b = prior - mean @ W
            scale = 126.0 / W.abs().max().clamp_min(1e-8)
            wf = (W.T * scale).round().clamp(-127, 127).to(torch.int8)
            bf = (b * scale).round().to(torch.int32)
            ov, ma, _ = compute_metrics(F.linear(vfeat, wf.float(), bf.float()).argmax(1).numpy(), vy_np)
            sc = 0.55 * ov + 0.45 * ma
            if sc > best_sc:
                best_sc = sc
                best_model = dict(model, wf=wf.numpy(), bf=bf.numpy())
                print(f"  [refit exp={exp_w} lam={lam}] val_ov={ov*100:.2f}% val_macro={ma*100:.2f}%", flush=True)
    return best_model


def write_packed_mem(path: Path, rows: np.ndarray, bits: int):
    rows = np.asarray(rows).reshape(len(rows), -1)
    mask = (1 << bits) - 1
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in rows:
            f.write("".join(f"{int(v) & mask:0{bits // 4}x}" for v in row[::-1]) + "\n")


def export_npu_mem(model: dict, mem_dir: Path):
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


def analyze_margin(val_scores, vy, test_scores, ey):
    def ev(scores, y, th):
        order = np.argsort(scores, axis=1)[:, ::-1]
        top1 = order[:, 0]
        margins = scores[np.arange(len(scores)), order[:, 0]] - scores[np.arange(len(scores)), order[:, 1]]
        eff = np.where(margins < th, REJECT_CLS, top1)
        pm = eff != REJECT_CLS
        prec = float((eff[pm] == y[pm]).mean()) if pm.sum() > 0 else 1.0
        cov = float(pm[y != REJECT_CLS].mean())
        rej = float((eff[y == REJECT_CLS] == REJECT_CLS).mean())
        return {"th": int(th), "prod_precision": prec, "prod_coverage": cov, "reject_recall": rej}

    v_ord = np.argsort(val_scores, axis=1)[:, ::-1]
    v_m = val_scores[np.arange(len(val_scores)), v_ord[:, 0]] - val_scores[np.arange(len(val_scores)), v_ord[:, 1]]
    ths = sorted(set([0] + [int(round(x / 500) * 500) for x in np.linspace(0, np.percentile(v_m, 65), 25)]))
    v_curve = [ev(val_scores, vy, th) for th in ths]
    t_curve = [ev(test_scores, ey, th) for th in ths]
    best_th = 0
    for r in v_curve:
        if r["prod_precision"] >= 0.945 and r["prod_coverage"] >= 0.78:
            best_th = r["th"]
            break
    if best_th == 0:
        best_th = max(v_curve, key=lambda r: r["prod_precision"] + 0.45 * r["reject_recall"] + 0.45 * r["prod_coverage"])["th"]
    return best_th, ev(test_scores, ey, best_th), t_curve


def plot_reports(history, test_preds, ey, test_scores, ex_np, margin_th, margin_curve, comparison):
    cn = [c["cn_name"] for c in CLASSES_5]

    # 1. Training curves
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=240)
    steps = [h["step"] for h in history]
    ax.plot(steps, [h["val_ov"] * 100 for h in history], lw=2.3, color="#1f77b4", label="INT8 validation accuracy (%)")
    ax.plot(steps, [h["val_ma"] * 100 for h in history], lw=2.3, ls="--", color="#ff7f0e", label="INT8 validation macro recall (5 classes, %)")
    ax.plot(steps, [h["val_rej"] * 100 for h in history], lw=2.0, ls="-.", color="#2a9d8f", label="INT8 validation foreign-object recall (%)")
    ax.axvline(140, color="#e63946", ls=":", lw=1.6, label="QAT starts (epoch 140)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("5-class INT8 CNN training (ResNet34 distillation and QAT)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8)
    ax.set_ylim(20, 104)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves_5cls.png")
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int32)
    for t, p in zip(ey, test_preds):
        cm[t, p] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.4, 6.4), dpi=240)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1.0)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(cn, fontsize=10.5)
    ax.set_yticklabels(cn, fontsize=10.5)
    ax.set_xlabel("Predicted class (FPGA INT8)", fontsize=11)
    ax.set_ylabel("Ground truth", fontsize=11)
    ax.set_title("5-class test set (n=937)", fontsize=12)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            cnt = cm[i, j]
            pct = cm_norm[i, j] * 100
            txt = f"{pct:.1f}%\n({cnt})" if cnt > 0 else "0"
            ax.text(j, i, txt, ha="center", va="center", color="white" if cm_norm[i, j] > 0.52 else "#222", fontsize=9.5, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall by row")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_5cls.png")
    plt.close(fig)

    # 3. FPGA Margin Rejection Curve
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=240)
    ths = [r["th"] for r in margin_curve]
    ax.plot(ths, [r["prod_precision"] * 100 for r in margin_curve], marker="o", ms=3.5, lw=2.3, color="#1d3557", label="Precision across four product lanes (%)")
    ax.plot(ths, [r["reject_recall"] * 100 for r in margin_curve], marker="s", ms=3.5, lw=2.2, color="#2a9d8f", label="Foreign objects routed to S5 (%)")
    ax.plot(ths, [r["prod_coverage"] * 100 for r in margin_curve], marker="^", ms=3.5, lw=2.0, ls="--", color="#e76f51", label="Product pass-through rate (%)")
    ax.axvline(margin_th, color="#e63946", ls=":", lw=2.0, label=f"Selected threshold MARGIN_TH = {margin_th}")
    ax.set_xlabel("Hardware margin threshold (top 1 minus top 2)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("FPGA rejection threshold trade-off (fpga_plc_bridge.v)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.8)
    ax.set_ylim(55, 102)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fpga_margin_rejection_5cls.png")
    plt.close(fig)

    # 4. Data Pruning & Evolution Comparison (10-class V1/V2/V3 vs 5-class V4 vs ResNet34)
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=240)
    labels = [c["label"] for c in comparison]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, [c["test_overall"] for c in comparison], width=w, label="Test accuracy (%)", color="#264653")
    b2 = ax.bar(x, [c["test_macro"] for c in comparison], width=w, label="Macro recall (%)", color="#2a9d8f")
    b3 = ax.bar(x + w, [c["reject_recall"] for c in comparison], width=w, label="Foreign-object recall (%)", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 114)
    ax.axvline(2.5, color="#667788", ls="--", lw=1.1)
    ax.set_title("Different tasks: V1-V3 use 10 classes, V4 and its teacher use 5")
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.legend(loc="upper center", ncol=3, fontsize=8.8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_evolution_final.png")
    plt.close(fig)

    # 5. Sample showcase (1x5 clean row!)
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 3.6), dpi=220)
    for c in range(NUM_CLASSES):
        ax = axes[c]
        idxs = np.where(ey == c)[0]
        ok = [i for i in idxs if test_preds[i] == c]
        pick = ok[0] if ok else idxs[0]
        img_disp = (ex_np[pick].astype(np.uint16) * 2).clip(0, 255).astype(np.uint8)
        s = test_scores[pick]
        order = np.argsort(s)[::-1]
        margin = int(s[order[0]] - s[order[1]])
        ax.imshow(img_disp)
        ax.set_title(
            f"{CLASSES_5[c]['station_name']}\nTrue: {cn[c]} / Pred: {cn[int(test_preds[pick])]}\nMargin = {margin}",
            fontsize=9.2,
            color="#1b7a3d" if test_preds[pick] == c else "#c1121f",
            fontweight="bold",
            pad=6,
        )
        ax.axis("off")
    fig.suptitle("5-class FPGA INT8 test predictions and PLC routing", fontsize=12, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.04, wspace=0.14)
    fig.savefig(OUT_DIR / "sample_predictions_5cls.png")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_5cls_from_cache()
    tx_np, _, ty_np, _ = data["train"]
    vx_np, _, vy_np, _ = data["val"]
    ex_np, ex_px16, ey_np, e_recs = data["test"]

    tx_gpu = torch.from_numpy(tx_np).permute(0, 3, 1, 2).to(device)
    vx_gpu = torch.from_numpy(vx_np).permute(0, 3, 1, 2).to(device)
    ex_gpu = torch.from_numpy(ex_np).permute(0, 3, 1, 2).to(device)
    ty_gpu = torch.from_numpy(ty_np).to(device)

    cls_indices = [np.where(ty_np == c)[0] for c in range(NUM_CLASSES)]
    cls_counts = np.array([len(ix) for ix in cls_indices], dtype=np.float64)
    cls_probs = np.power(cls_counts, 0.32)
    cls_probs[REJECT_CLS] *= 1.25
    cls_probs[3] *= 1.15  # naishu
    cls_probs /= cls_probs.sum()

    ce_weights = torch.tensor([1.05, 0.90, 1.10, 1.25, 1.25], device=device)

    rng_cal = np.random.default_rng(42)
    cal_ids = []
    for c in range(NUM_CLASSES):
        cal_ids.extend(rng_cal.choice(cls_indices[c], size=32, replace=len(cls_indices[c]) < 32).tolist())
    calib_x = tx_gpu[cal_ids].float()

    # 1. ResNet34 Teacher
    teacher, prep_fn, teacher_res = train_teacher(
        tx_gpu, ty_gpu, vx_gpu, vy_np, ex_gpu, ey_np, cls_indices, cls_probs, device
    )

    # 2. Train 5-Class Student (140ep KD + 35ep STE QAT)
    print("\n--- Training 5-Class V4 FPGA Student (140ep ResNet34 KD + 35ep STE QAT) ---", flush=True)
    t0 = time.time()
    torch.manual_seed(2029)
    np.random.seed(2029)
    rng = np.random.default_rng(2029)

    net = NaiSortNet5QAT(WIDTHS, NUM_CLASSES, cosine=True).to(device)
    total_epochs = 175
    qat_start = 141
    opt = torch.optim.AdamW(net.parameters(), lr=2.3e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=4e-5)

    steps_per_epoch = 60
    batch_size = 64
    T_kd = 3.5
    alpha_kd = 0.55

    history = []
    best_sc, best_qmodel = -1.0, None

    for ep in range(1, total_epochs + 1):
        if ep == qat_start:
            net.qat_enabled = True
            print("  >>> Entering STE QAT phase <<<", flush=True)
        net.train()
        for _ in range(steps_per_epoch):
            chosen = rng.choice(NUM_CLASSES, size=batch_size, p=cls_probs)
            ids = [int(rng.choice(cls_indices[c])) for c in chosen]
            bx = gpu_augment(tx_gpu[ids].float(), strong=(ep < qat_start))
            by = ty_gpu[ids]
            with torch.no_grad():
                t_logits = teacher(prep_fn(bx))
            s_logits = net(bx)
            ce = F.cross_entropy(s_logits, by, weight=ce_weights, label_smoothing=0.03)
            kd = F.kl_div(F.log_softmax(s_logits / T_kd, dim=1), F.softmax(t_logits / T_kd, dim=1), reduction="batchmean") * (T_kd * T_kd)
            loss = (1.0 - alpha_kd) * ce + alpha_kd * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == total_epochs:
            qm = quantize_model(net, calib_x)
            vp = int8_forward_gpu(vx_gpu, qm).argmax(1).cpu().numpy()
            ov, ma, per = compute_metrics(vp, vy_np)
            sc = 0.50 * ov + 0.40 * ma + 0.10 * per[REJECT_CLS]
            history.append({"step": ep, "val_ov": ov, "val_ma": ma, "val_rej": per[REJECT_CLS]})
            if sc > best_sc:
                best_sc = sc
                best_qmodel = qm
            if ep % 25 == 0 or ep == qat_start or ep == total_epochs:
                print(f"  V4-5cls ep={ep:3d}/{total_epochs} (QAT={net.qat_enabled}) | INT8 val_ov={ov*100:.2f}% val_macro={ma*100:.2f}% reject={per[REJECT_CLS]*100:.1f}%", flush=True)

    best_qmodel = refit_head(best_qmodel, tx_gpu, ty_np, vx_gpu, vy_np)
    print(f"--> V4 5-Class Student done in {time.time()-t0:.1f}s", flush=True)

    val_scores = int8_forward_gpu(vx_gpu, best_qmodel).cpu().numpy()
    test_scores = int8_forward_gpu(ex_gpu, best_qmodel).cpu().numpy()
    test_preds = test_scores.argmax(1)
    test_ov, test_ma, test_per = compute_metrics(test_preds, ey_np)

    margin_th, margin_test, margin_curve = analyze_margin(val_scores, vy_np, test_scores, ey_np)

    # Bit-exact verification & export 5 golden RGB565 frames + 1 low-confidence test frame!
    golden_dir = OUT_DIR / "golden_vectors"
    golden_dir.mkdir(parents=True, exist_ok=True)
    golden_manifest = []
    bit_exact = 0
    for c in range(NUM_CLASSES):
        idxs = np.where(ey_np == c)[0]
        ok_idxs = [i for i in idxs if test_preds[i] == c]
        # Prefer high-margin confident sample for the 4 product classes
        if ok_idxs:
            margins_ok = [int(np.sort(test_scores[i])[-1] - np.sort(test_scores[i])[-2]) for i in ok_idxs]
            pick = int(ok_idxs[int(np.argmax(margins_ok))])
        else:
            pick = int(idxs[0])
        scores_i32 = exact_npu_integer_forward(ex_px16[pick], best_qmodel)
        gpu_i32 = np.round(test_scores[pick]).astype(np.int32)
        if np.array_equal(scores_i32, gpu_i32):
            bit_exact += 1
        mem_path = golden_dir / f"frame_cls{c}_{CLASSES_5[c]['class_name']}.mem"
        with mem_path.open("w", encoding="ascii", newline="\n") as f:
            for pix in ex_px16[pick].reshape(-1):
                f.write(f"{int(pix) & 0xFFFF:04x}\n")
        order = np.argsort(scores_i32)[::-1]
        margin = int(scores_i32[order[0]] - scores_i32[order[1]])
        golden_manifest.append({
            "class_id": c,
            "class_name": CLASSES_5[c]["class_name"],
            "cn_name": CLASSES_5[c]["cn_name"],
            "plc_output": CLASSES_5[c]["plc_output"],
            "sample_id": e_recs[pick]["sample_id"],
            "image_rel_path": e_recs[pick]["rel_path"],
            "frame_mem": mem_path.name,
            "expected_pred": int(order[0]),
            "expected_margin": margin,
            "expected_plc_code": REJECT_CLS if margin < margin_th else int(order[0]),
            "low_conf_rejected": bool(margin < margin_th),
            "expected_scores": [int(v) for v in scores_i32],
        })

    # Also export 1 real ambiguous low-margin sample (< margin_th) specifically to prove FPGA confidence rejection in RTL waveform!
    all_ord = np.argsort(test_scores, axis=1)[:, ::-1]
    all_m = test_scores[np.arange(len(test_scores)), all_ord[:, 0]] - test_scores[np.arange(len(test_scores)), all_ord[:, 1]]
    ambig_cands = [i for i in range(len(test_scores)) if all_ord[i, 0] != REJECT_CLS and 0 < all_m[i] < max(margin_th, 1500)]
    if ambig_cands:
        pick_amb = int(ambig_cands[0])
        s_amb = exact_npu_integer_forward(ex_px16[pick_amb], best_qmodel)
        mem_amb = golden_dir / "frame_low_conf_reject.mem"
        with mem_amb.open("w", encoding="ascii", newline="\n") as f:
            for pix in ex_px16[pick_amb].reshape(-1):
                f.write(f"{int(pix) & 0xFFFF:04x}\n")
        ord_a = np.argsort(s_amb)[::-1]
        golden_manifest.append({
            "class_id": int(ey_np[pick_amb]),
            "class_name": "low_conf_demo",
            "cn_name": "Low margin (reject)",
            "plc_output": "Q0.5",
            "sample_id": e_recs[pick_amb]["sample_id"],
            "image_rel_path": e_recs[pick_amb]["rel_path"],
            "frame_mem": mem_amb.name,
            "expected_pred": int(ord_a[0]),
            "expected_margin": int(s_amb[ord_a[0]] - s_amb[ord_a[1]]),
            "expected_plc_code": REJECT_CLS,
            "low_conf_rejected": True,
            "expected_scores": [int(v) for v in s_amb],
        })

    np.savez_compressed(OUT_DIR / "integer_model.npz", **best_qmodel)
    export_npu_mem(best_qmodel, OUT_DIR / "mem")
    (golden_dir / "golden_manifest.json").write_text(json.dumps(golden_manifest, ensure_ascii=False, indent=2), "utf-8")
    (OUT_DIR / "classes_5.json").write_text(json.dumps(CLASSES_5, ensure_ascii=False, indent=2), "utf-8")

    total_w = sum(best_qmodel[k].size for k in ("w0", "w1", "w2", "w3", "wf"))
    total_b = sum(best_qmodel[k].size for k in ("b0", "b1", "b2", "b3", "bf"))

    comparison = [
        {"label": "V1 Scratch, 10 classes\n(51.7 KiB)", "test_overall": 80.48, "test_macro": 57.79, "reject_recall": 73.3},
        {"label": "V2 KD, 10 classes\n(51.7 KiB)", "test_overall": 86.25, "test_macro": 56.89, "reject_recall": 69.0},
        {"label": "V3 QAT, 10 classes\n(51.7 KiB)", "test_overall": 83.53, "test_macro": 58.63, "reject_recall": 81.9},
        {"label": "V4 QAT, 5 classes\n(48.9 KiB)", "test_overall": round(test_ov * 100, 2), "test_macro": round(test_ma * 100, 2), "reject_recall": round(test_per[REJECT_CLS] * 100, 2)},
        {"label": "ResNet34, 5 classes\n(FP32 85MB)", "test_overall": teacher_res["test_overall"], "test_macro": teacher_res["test_macro"], "reject_recall": teacher_res["reject_recall"]},
    ]

    report = {
        "model_name": "NaiSortNet5-V4-QAT-INT8",
        "widths": list(WIDTHS),
        "shifts": list(SHIFTS),
        "num_classes": NUM_CLASSES,
        "quantized_rom_bytes": int(total_w + total_b * 4),
        "bit_exact_verified": f"{bit_exact}/{NUM_CLASSES}",
        "test_5cls_overall_acc": round(test_ov * 100, 2),
        "test_5cls_macro_acc": round(test_ma * 100, 2),
        "test_reject_recall": round(test_per[REJECT_CLS] * 100, 2),
        "recommended_fpga_margin_th": int(margin_th),
        "with_fpga_margin_rejection_test": {
            "product_4lane_precision_pct": round(margin_test["prod_precision"] * 100, 2),
            "product_pass_through_pct": round(margin_test["prod_coverage"] * 100, 2),
            "reject_lane_recall_pct": round(margin_test["reject_recall"] * 100, 2),
        },
        "ablation_comparison": comparison,
        "per_class_test": [
            {
                "class_id": i,
                "class_name": CLASSES_5[i]["class_name"],
                "cn_name": CLASSES_5[i]["cn_name"],
                "plc_output": CLASSES_5[i]["plc_output"],
                "test_count": int((ey_np == i).sum()),
                "correct": int(((ey_np == i) & (test_preds == i)).sum()),
                "accuracy_pct": round(test_per[i] * 100, 2),
            }
            for i in range(NUM_CLASSES)
        ],
    }
    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    plot_reports(history, test_preds, ey_np, test_scores, ex_np, margin_th, margin_curve, comparison)

    print("\n=== V4 GOLDEN 5-CLASS FINAL SUMMARY ===")
    print(f"Bit-exact: {bit_exact}/{NUM_CLASSES} | ROM: {(total_w + total_b * 4)/1024:.2f} KiB")
    print(f"Test Overall: {test_ov*100:.2f}% | Test Macro: {test_ma*100:.2f}% | Foreign-Object Recall: {test_per[REJECT_CLS]*100:.2f}%")
    print(
        f"With FPGA MARGIN_TH={margin_th}: Product 4-Lane Precision={margin_test['prod_precision']*100:.2f}% | "
        f"Foreign-Object Intercept={margin_test['reject_recall']*100:.2f}% | "
        f"Normal Pass-through={margin_test['prod_coverage']*100:.2f}%"
    )
    for item in report["per_class_test"]:
        print(
            f"  [{item['class_id']}] {item['class_name']:12s} ({item['cn_name']:6s}) -> {item['plc_output']} : "
            f"{item['correct']:3d}/{item['test_count']:3d} ({item['accuracy_pct']:5.1f}%)"
        )


if __name__ == "__main__":
    main()
