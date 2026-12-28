"""Reframe a landscape video to 9:16 with CutGuard.

python infer.py input.mp4 --out output.mp4
python infer.py input.mp4 --out output.mp4 --baseline vinet_s_dhf1k.pt   # side by side
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from cutguard_model import blend, make_controller

HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BLUE, RED, WHITE = (255, 144, 30), (40, 40, 235), (255, 255, 255)


def load_vinet(path):
    sys.path.insert(0, str(HERE / "vinet_v2" / "ViNet_S"))
    from ViNet_S_model import VideoSaliencyModel
    m = VideoSaliencyModel()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    return m.to(DEV).eval()


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    size = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30
    small, tiny = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        small.append(np.asarray(Image.fromarray(rgb).resize((384, 224), Image.BILINEAR)))
        tiny.append(cv2.resize(rgb, (48, 27), interpolation=cv2.INTER_AREA))
    cap.release()
    if not small:
        raise SystemExit(f"could not read {path}")
    return small, np.stack(tiny), size


@torch.no_grad()
def find_cuts(tiny, thr=0.5):
    """First frame of each new shot, for hard cuts and gradual transitions."""
    import transnetv2_pytorch
    from transnetv2_pytorch import TransNetV2
    net = TransNetV2(device=DEV)
    w = next(Path(transnetv2_pytorch.__file__).parent.rglob("*.pth"))
    net.load_state_dict(torch.load(w, map_location="cpu"))
    net = net.to(DEV).eval()
    n = len(tiny)
    pad = np.concatenate([np.repeat(tiny[:1], 25, 0), tiny,
                          np.repeat(tiny[-1:], 75 - (n % 50 or 50), 0)])
    score = []
    for s in range(0, len(pad) - 99, 50):
        one, extra = net(torch.from_numpy(pad[s:s + 100])[None].to(DEV))
        both = torch.maximum(one[0, 25:75, 0], extra["many_hot"][0, 25:75, 0])
        score.append(torch.sigmoid(both.float()).cpu())
    score = torch.cat(score).numpy()[:n]
    diff = np.zeros(n)
    diff[1:] = np.abs(np.diff(tiny.astype(np.int16), axis=0)).mean((1, 2, 3))
    on = np.concatenate([[False], score > thr, [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    starts = []
    for a, b in zip(edges[::2], edges[1::2]):
        cand = np.arange(max(a, 1), min(b + 1, n))
        if len(cand) == 0:
            continue
        c = int(cand[np.argmax(diff[cand])])
        hard = b - a <= 2 or diff[c] / max(diff[cand].sum(), 1e-6) > 0.6
        starts.append(c if hard else min(int(b), n - 1))
    return sorted(set(starts))


@torch.inference_mode()
def predict(net, small, ts, floors, bs=4):
    """floor 0 = normal window; floor = cut frame removes the old shot."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1, 1)
    out = []
    for a in range(0, len(ts), bs):
        x = np.stack([np.stack([small[max(j, fl, 0)] for j in range(t - 31, t + 1)])
                      for t, fl in zip(ts[a:a + bs], floors[a:a + bs])])
        x = torch.from_numpy(x).to(DEV).permute(0, 4, 1, 2, 3).contiguous().float()
        p = net((x / 255 - mean) / std)
        p = p / p.sum((1, 2), keepdim=True)
        out.append(p.reshape(-1, 56, 4, 96, 4).sum((2, 4)).cpu().numpy())
    return np.concatenate(out)


def cutguard(net, ctl, small, starts):
    """Saliency for every frame, plus the mean blend weight near cuts."""
    ts = list(range(len(small)))
    maps = predict(net, small, ts, [0] * len(ts))
    near = [(t, max(q for q in starts if q <= t)) for t in ts
            if any(0 <= t - q < 30 for q in starts)]
    betas = {}
    if near:
        frames = [t for t, _ in near]
        new = predict(net, small, frames, [q for _, q in near])
        with torch.no_grad():
            p, b = blend(ctl, torch.from_numpy(maps[frames]), torch.from_numpy(new),
                         torch.tensor([t - q for t, q in near]).float())
        for j, t in enumerate(frames):
            maps[t] = p[j].numpy()
            betas[t] = float(b[j].mean())
    return maps, betas


def text(img, s, xy, color=WHITE, scale=0.8):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--weights", default=str(HERE / "weights" / "ft_vinet_best.pt"))
    ap.add_argument("--controller", default=str(HERE / "weights" / "spatial_ft.pt"))
    ap.add_argument("--baseline", help="original ViNet-S weights, for a side-by-side video")
    ap.add_argument("--credit", default="")
    args = ap.parse_args()

    small, tiny, (w, h, fps) = read_video(args.video)
    starts = find_cuts(tiny)
    print(f"{len(small)} frames, {len(starts)} transitions, device {DEV}")
    ctl = make_controller()
    ctl.load_state_dict(torch.load(args.controller, map_location="cpu", weights_only=True))
    ctl.eval()

    ts = list(range(len(small)))
    views = []
    if args.baseline:
        views.append(("Original ViNet-S", BLUE,
                      predict(load_vinet(args.baseline), small, ts, [0] * len(ts))))
    ours, betas = cutguard(load_vinet(args.weights), ctl, small, starts)
    views.append(("CutGuard (ours)", RED, ours))

    cw_px = min(w, int(round(h * 9 / 16)))
    W, TOP = 720, 576
    H = 40 + TOP + 50 + 640
    raw = str(Path(args.out).with_suffix(".raw.mp4"))
    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cap = cv2.VideoCapture(args.video)
    pos = [None] * len(views)
    for t in ts:
        ok, frame = cap.read()
        if not ok:
            break
        top, lefts = frame.copy(), []
        for m, (_, color, maps) in enumerate(views):
            prof = np.interp((np.arange(w) + 0.5) * 96 / w - 0.5, np.arange(96), maps[t].sum(0))
            cs = np.concatenate([[0], np.cumsum(prof)])
            target = int(np.argmax(cs[cw_px:] - cs[:len(cs) - cw_px]))
            jump = pos[m] is None or t in starts
            pos[m] = target if jump else pos[m] + 0.15 * (target - pos[m])
            lefts.append(int(round(pos[m])))
            cv2.rectangle(top, (lefts[m], 2), (lefts[m] + cw_px - 1, h - 3), color, max(3, w // 250))
        s = min(W / w, TOP / h)
        tw, th = int(w * s), int(h * s)
        y0, x0 = 40 + (TOP - th) // 2, (W - tw) // 2
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[y0:y0 + th, x0:x0 + tw] = cv2.resize(top, (tw, th))
        text(canvas, args.credit, (10, y0 + th + 25), scale=0.45)
        if any(0 <= t - q < 15 for q in starts):
            text(canvas, "CUT", (10, 28), RED, 1.0)
        if t in betas:
            text(canvas, "new-shot weight", (390, 28), scale=0.5)
            cv2.rectangle(canvas, (540, 14), (710, 30), (90, 90, 90), 1)
            cv2.rectangle(canvas, (540, 14), (540 + int(170 * betas[t]), 30), RED, -1)
        x_off = (W - 360 * len(views)) // 2
        for m, (name, color, _) in enumerate(views):
            x = x_off + 360 * m
            text(canvas, name, (x + 10, 40 + TOP + 32), color)
            canvas[H - 640:, x:x + 360] = cv2.resize(frame[:, lefts[m]:lefts[m] + cw_px], (360, 640))
        writer.write(canvas)
    cap.release()
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-i", args.video,
                    "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", args.out], check=True)
    Path(raw).unlink()
    print("saved", args.out)


if __name__ == "__main__":
    main()
