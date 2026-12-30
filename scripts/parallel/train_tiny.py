"""Train a separate 4/8/16/24 channel network, distilling the frozen V4 on train only."""

import sys
import time
import json
import torch
import numpy as np
from torch.nn import functional as F
from rtl import ROOT, CFG, generate

sys.path.insert(0, str(ROOT / "scripts"))
import train_fpga_cnn5 as cnn

out = ROOT / "model/cnn5_tiny"
out.mkdir(exist_ok=True)
torch.manual_seed(402)
rng = np.random.default_rng(402)
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32 = False
with np.load(ROOT / "model/cnn5_int8/integer_model.npz") as src:
    teacher = dict(src)
with np.load(cnn.CACHE10_PATH) as src:

    def data(split):
        y = src[split + "_y"]
        keep = np.isin(y, cnn.KEEP_OLD_IDS)
        x = cnn.rgb565_to_ch7(src[split + "_px16"][keep])
        return torch.tensor(x, device="cuda").permute(
            0, 3, 1, 2
        ).contiguous(), torch.tensor(
            [cnn.OLD_TO_NEW[int(c)] for c in y[keep]], device="cuda"
        )

    x, y = data("train")
    v, vy = data("val")
    e, ey = data("test")
net = cnn.NaiSortNet5QAT(CFG["tiny"][0]).cuda()
opt = torch.optim.AdamW(net.parameters(), lr=0.005)
epochs = 105
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
best = -1
prob = torch.bincount(y).float().pow(-0.70)[y]
t = time.perf_counter()


@torch.no_grad()
def score(q, xx, yy):
    logits = torch.cat([cnn.int8_forward_gpu(b, q) for b in xx.split(96)])
    scores = logits.cpu().numpy()
    metrics = cnn.compute_metrics(scores.argmax(1), yy.cpu().numpy())
    return scores, metrics


for ep in range(epochs):
    net.train()
    net.qat_enabled = ep >= 88
    for ids in torch.multinomial(prob, 48 * 96, True).split(96):
        bx = cnn.gpu_augment(x[ids].float(), strong=False)
        with torch.no_grad():
            soft = F.softmax(cnn.int8_forward_gpu(bx, teacher) / 28000.0, dim=1)
        pred = net(bx)
        loss = 0.62 * F.cross_entropy(
            pred, y[ids], label_smoothing=0.02
        ) + 0.38 * 4 * F.kl_div(F.log_softmax(pred / 2, 1), soft, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sch.step()
    if (ep + 1) % 5 == 0:
        net.eval()
        model = cnn.quantize_model(net, x[:160].float())
        scores, (acc, macro, _) = score(model, v, vy)
        print(
            ep + 1,
            round(time.perf_counter() - t, 1),
            round(acc, 4),
            round(macro, 4),
            flush=True,
        )
        rank = acc * 0.55 + macro * 0.45
        if rank > best:
            best = rank
            chosen = ep + 1
            np.savez_compressed(out / "integer_model.npz", **model)
with np.load(out / "integer_model.npz") as src:
    q = dict(src)
scores, (acc, macro, rec) = score(q, e, ey)
pred = scores.argmax(1)
margin = np.partition(scores, -2, axis=1)[:, -2:]
lane = np.where(margin[:, 1] - margin[:, 0] < 11500, 4, pred)
truth = ey.cpu().numpy()
stats = dict(
    epoch=chosen,
    accuracy=acc,
    macro=macro,
    per_class=rec,
    threshold=11500,
    accepted=int((lane != 4).sum()),
    count=len(truth),
    precision=float((lane[lane != 4] == truth[lane != 4]).mean()),
    coverage=float((lane[truth != 4] != 4).mean()),
    foreign_reject=float((lane[truth == 4] == 4).mean()),
)
print(stats)
(out / "eval.json").write_text(json.dumps(stats, indent=2))
generate("tiny")
