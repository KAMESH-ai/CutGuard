# CutGuard: cut-aware video saliency for 9:16 auto-reframing

Team Saccade, SIC Hackathon 2026, Problem 1: Video Saliency Detection with Temporal
Boundary Consistency

After a cut, a saliency model that reads past frames is still influenced by the previous
shot. CutGuard learns how much of that old context to keep, frame by frame and location by
location.

## How it works

1. **TransNet V2** finds hard cuts and gradual transitions.
2. For 30 frames after a cut, **ViNet-S runs twice**: once with its normal 32-frame window
   (`P_old`), and once with old-shot frames replaced by the first new frame (`P_new`).
3. A small **spatial controller** (3-layer CNN, 8,433 parameters) predicts a weight at each
   location: `P = (1 - beta) * P_old + beta * P_new`, rescaled to sum to 1.
4. The **9:16 crop** follows the saliency map, smoothed within a shot and restarted at cuts.

ViNet-S is fine-tuned on 44 DIEM videos (validation CC 0.706 to 0.741).

## Results

DIEM, 30 test videos, 196 hard cuts, first 30 frames after each cut.

| Method | CC ↑ | NSS ↑ | SIM ↑ | AUC-J ↑ | Excess Bleed ↓ | Total Gap ↓ | Recovery (frames) ↓ |
|---|---|---|---|---|---|---|---|
| ViNet-S (baseline) | 0.6955 | 2.989 | 0.565 | 0.928 | 0.0606 | 0.0858 | 2.05 |
| Reset at cuts | 0.6434 | 2.770 | 0.532 | 0.915 | **0.0387** | 0.0947 | 5.77 |
| Fixed fade | 0.7044 | 3.034 | 0.570 | 0.930 | 0.0489 | **0.0766** | 1.92 |
| CutGuard, Round 1 | 0.7100 | 3.050 | 0.579 | 0.930 | 0.0483 | 0.0781 | 1.71 |
| ViNet-S, fine-tuned | 0.7230 | 3.048 | 0.583 | 0.931 | 0.0534 | 0.0845 | 1.37 |
| **CutGuard, fine-tuned (ours)** | **0.7286** | **3.080** | **0.591** | **0.932** | 0.0467 | 0.0790 | **1.32** |

**Reset** uses only `P_new`. **Fixed fade** moves from `P_old` to `P_new` over 20 frames with a
simple formula instead of a learned controller.

Bold marks the best value in each column. Compared with ViNet-S: CC +0.033 (95% interval
0.023 to 0.041) and Excess Bleed 23% lower. Gaze inside the 9:16 crop rises from 88.1% to
88.9%.

![Comparison](results/comparison_chart.png)

### Whole-video and object-boundary results

Two 3-second windows from each of the 30 test videos.

| Method | CC ↑ | NSS ↑ | SIM ↑ | AUC-J ↑ | s-AUC ↑ | TCC ↑ | Flicker (ideal 1) | Object gap to human ↓ |
|---|---|---|---|---|---|---|---|---|
| Static (one frame) | 0.662 | 3.068 | 0.529 | 0.906 | 0.733 | 0.758 | **0.828** | 0.157 |
| ViNet-S (baseline) | 0.711 | 3.281 | 0.572 | 0.921 | **0.773** | 0.791 | 0.814 | 0.135 |
| ViNet-S, fine-tuned | 0.745 | 3.317 | 0.589 | **0.924** | 0.769 | 0.790 | 0.738 | 0.136 |
| **CutGuard (ours)** | **0.747** | **3.326** | **0.591** | **0.924** | 0.770 | **0.793** | 0.734 | **0.133** |

Against ViNet-S, CC, SIM and AUC-J are clearly better and flicker is clearly worse. NSS,
s-AUC, TCC and object gap show no clear difference.

- **TCC** (temporal change consistency): SSIM between the frame-to-frame changes of the
  prediction and of human gaze, following Zhang et al., ICCV 2019.
- **Object gap:** difference between model and human attention inside the attended object,
  outlined by SAM 2 at the gaze peak (410 frames; some masks are imperfect).

### Our boundary-consistency measures

- **Old-shot region:** top 10% of human gaze in the 10 frames before a cut, minus where
  viewers settle in the new shot.
- **Excess Bleed:** model attention on that region above human attention.
- **Total Gap:** absolute difference between model and human attention there.
- **Recovery:** first frame reaching 90% of ViNet-S's settled CC.

## Demo

[Watch the demo video](demo/cutguard_sintel.mp4): original ViNet-S (blue) and CutGuard (red)
on the Sintel trailer. This clip has no eye-tracking data, so it shows how the crop behaves,
not which model is more accurate.

Sintel (c) Blender Foundation | durian.blender.org, CC BY 3.0

## Run it

```bash
git clone https://github.com/KAMESH-ai/CutGuard.git
cd CutGuard
pip install -r requirements.txt
pip install --no-deps transnetv2-pytorch ffmpeg-python future
git clone https://github.com/ViNet-Saliency/vinet_v2
python infer.py input.mp4 --out output.mp4
```

`ffmpeg` must be installed. A GPU is strongly recommended. For a side-by-side video, download
`vinet_s_dhf1k.pt` from the ViNet-S authors and add `--baseline vinet_s_dhf1k.pt`.

## Repository

| Path | Contents |
|---|---|
| `infer.py` | Full pipeline on any video |
| `cutguard_model.py` | Spatial controller and blending |
| `evaluate.py` | Scores saved cut windows |
| `weights/` | Fine-tuned ViNet-S and controller |
| `notebooks/01_round1.ipynb` | Data preparation, cut detection, cut windows, Round 1 tests |
| `notebooks/02_finetune.ipynb` | Fine-tuning, controller training, comparison, v2 experiment |
| `notebooks/03_metrics.ipynb` | Whole-video metrics, bleed penalty test, SAM 2 metric |
| `results/` | Tables and charts |
| `demo/` | Demo video |
| `presentation/` | Slides |

The notebooks were run on Tesla T4 GPUs with the DIEM dataset. Change the file paths to match
your setup. Outputs are cleared.

## Limitations

- **Not real time:** one ViNet-S pass takes about 121 ms on a Tesla T4, and two passes are
  needed just after a cut. Phone speed and power are not measured.
- Object-boundary alignment is not improved, and within-shot flicker is slightly worse than
  ViNet-S (0.73 against 0.81, ideal 1), mostly because of fine-tuning.
- Resetting at cuts gives lower Excess Bleed than ours, but much lower CC.
- The gain in the 9:16 crop is small: clearly better on 8 of 196 cuts, clearly worse on 2.
- One dataset; cuts were detected automatically and only a sample was checked; the 30 test
  videos were used in several experiments.

See [NOTICE.md](NOTICE.md) for licences.
