"""Rescore the saved TextBack images without the double normalisation.

Usage: python scripts/rescore_saved_images.py <TextBack folder> <output folder> [--limit N]
Reads the saved images and checkpoint only; the original results are not changed.

legacy    : torchvision V2 preprocessing (resize 232 bilinear, crop 224, normalise)
            followed by the model's own normalisation, i.e. the original bug
fixed     : RobustBench preprocessing (resize 256 bicubic, crop 224), normalised once. MAIN RESULT
fixed_232 : the original resize and crop, normalised once (isolates the bug)
"""
import csv, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

IDX = {"tabby": 281, "cowboy hat": 515, "sports car": 817, "book jacket": 921, "volcano": 980}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class Block(nn.Module):
    def __init__(s, i, w, stride, down):
        super().__init__()
        s.conv1 = nn.Conv2d(i, w, 1, bias=False); s.bn1 = nn.BatchNorm2d(w)
        s.conv2 = nn.Conv2d(w, w, 3, stride, 1, bias=False); s.bn2 = nn.BatchNorm2d(w)
        s.conv3 = nn.Conv2d(w, 4 * w, 1, bias=False); s.bn3 = nn.BatchNorm2d(4 * w)
        s.downsample = nn.Sequential(nn.Conv2d(i, 4 * w, 1, stride, bias=False), nn.BatchNorm2d(4 * w)) if down else None
    def forward(s, x):
        y = F.relu(s.bn1(s.conv1(x))); y = F.relu(s.bn2(s.conv2(y))); y = s.bn3(s.conv3(y))
        return F.relu(y + (s.downsample(x) if s.downsample else x))

class ResNet50(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); s.bn1 = nn.BatchNorm2d(64)
        i = 64
        for n, (w, k, st) in enumerate([(64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)], 1):
            b = []
            for j in range(k):
                b.append(Block(i, w, st if j == 0 else 1, j == 0)); i = 4 * w
            setattr(s, f"layer{n}", nn.Sequential(*b))
        s.fc = nn.Linear(2048, 1000)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.bn1(s.conv1(x))), 3, 2, 1)
        x = s.layer4(s.layer3(s.layer2(s.layer1(x))))
        return s.fc(x.mean((2, 3)))

def load(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    sd = c.get("model", c.get("state_dict", c)) if isinstance(c, dict) else c
    want = ResNet50().state_dict().keys(); out = {}; extra = []
    for k, v in sd.items():
        # strip wrapper names such as module.model. from the front
        q = k
        while q not in want and "." in q: q = q.split(".", 1)[1]
        if q in want: out[q] = v
        else: extra.append(k)
    net = ResNet50(); net.load_state_dict(out, strict=True)
    print("checkpoint keys not used:", extra[:4], len(extra))
    return net.eval()

def crop(im, size, how):
    w, h = im.size
    w, h = (size, int(size * h / w)) if w <= h else (int(size * w / h), size)
    im = im.resize((w, h), how); l, t = int(round((w - 224) / 2)), int(round((h - 224) / 2))
    im = im.crop((l, t, l + 224, t + 224))
    return torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(224, 224, 3).permute(2, 0, 1).float() / 255

def inputs(p):
    im = Image.open(p).convert("RGB")
    a, b = crop(im, 232, Image.BILINEAR), crop(im, 256, Image.BICUBIC)
    n = lambda x: (x - MEAN) / STD
    return n(n(a)), n(b), n(a)      # the last n() is the model's own normalisation

def main():
    tb, out = Path(sys.argv[1]), Path(sys.argv[2]); lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
    net = load(tb / "models/imagenet/Linf/Salman2020Do_R50.pt")
    jobs = []
    for kind, f in (("generated", "inference_results.csv"), ("real", "real_subset_predictions.csv")):
        rows = list(csv.DictReader(open(tb / "results" / f, encoding="utf-8")))
        jobs += [(kind, r) for r in (rows[:: max(1, len(rows) // lim)] if lim else rows)]
    res = []; t0 = time.time(); B = 32
    with torch.inference_mode():
        for s in range(0, len(jobs), B):
            part = jobs[s:s + B]
            xs = [inputs(tb / r["image_path"].replace("\\", "/")) for _, r in part]
            pr = [net(torch.stack([x[v] for x in xs])).softmax(1) for v in range(3)]
            for n, (kind, r) in enumerate(part):
                d = dict(kind=kind, target_class=r["target_class"], image=r["image_path"], saved_conf=float(r["target_confidence"]), saved_rank=int(r["target_rank"]))
                for v, name in enumerate(("legacy", "fixed", "fixed_232")):
                    p = pr[v][n]; t = p[IDX[r["target_class"]]]
                    d[name + "_conf"] = t.item(); d[name + "_rank"] = int((p > t).sum()) + 1; d[name + "_top1_index"] = int(p.argmax())
                res.append(d)
    print("images", len(res), "seconds", round(time.time() - t0, 1))
    df = [abs(d["legacy_conf"] - d["saved_conf"]) for d in res]
    print("reproduction of saved scores: max conf diff %.4f, mean %.5f, same rank %d/%d, same top-1 hit %d/%d" % (max(df), sum(df) / len(df), sum(d["legacy_rank"] == d["saved_rank"] for d in res), len(res), sum((d["legacy_rank"] == 1) == (d["saved_rank"] == 1) for d in res), len(res)))
    summ = []
    for kind in ("generated", "real"):
        for c in IDX:
            q = [d for d in res if d["kind"] == kind and d["target_class"] == c]
            if not q: continue
            e = dict(kind=kind, target_class=c, n=len(q))
            for name in ("saved", "fixed", "fixed_232"):
                for k in (1, 5): e[f"{name}_top{k}"] = round(sum(d[name + "_rank"] <= k for d in q) / len(q), 3)
            summ.append(e); print(e)
    if not lim:
        for name, rows in (("rescored_images.csv", res), ("rescored_summary.csv", summ)):
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

main()
