"""Score CutGuard on saved cut windows: python evaluate.py path/to/maps_test_ft

Each .npz holds Po, Pn, G (30x56x96), R (56x96) and kind. The notebooks create them.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from cutguard_model import blend, make_controller

ctl = make_controller()
ctl.load_state_dict(torch.load(Path(__file__).parent / "weights" / "spatial_ft.pt",
                               map_location="cpu", weights_only=True))
files = sorted(Path(sys.argv[1]).glob("*.npz"))
assert files, "no .npz files found"


def norm(a):
    a = a.astype(np.float32)
    return torch.from_numpy(a / a.sum((-1, -2), keepdims=True))


rows = {}
with torch.no_grad():
    for f in files:
        z = np.load(f)
        po, pn, g = norm(z["Po"]), norm(z["Pn"]), norm(z["G"])
        r = torch.from_numpy(z["R"].astype(np.float32))
        ours, _ = blend(ctl, po, pn, torch.arange(30).float())
        kind = str(z["kind"]) if "kind" in z.files else "hard"
        for name, p in (("ViNet-S", po), ("CutGuard", ours)):
            a, b = p - p.mean((1, 2), keepdim=True), g - g.mean((1, 2), keepdim=True)
            cc = (a * b).sum((1, 2)) / ((a * a).sum((1, 2)) * (b * b).sum((1, 2))).sqrt()
            d = (p * r).sum((1, 2)) - (g * r).sum((1, 2))
            rows.setdefault((kind, name), []).append(
                [cc.mean().item(), d.clamp(min=0).mean().item(), d.abs().mean().item()])
for (kind, name), v in sorted(rows.items()):
    cc, eb, gap = np.mean(v, 0)
    print(f"{kind:8s} {name:9s} cuts {len(v):3d} | CC {cc:.4f} | Excess Bleed {eb:.4f} | Total Gap {gap:.4f}")
