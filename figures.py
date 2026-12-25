"""Figure that needs no trained model: MAE random masking of real CIFAR-10 images.
Run: python figures.py --data-root data   (needs matplotlib)"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from process import patchify, random_masking, unpatchify
from train import parse_args

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(0)
patch = parse_args([]).patch_size
ds = torchvision.datasets.CIFAR10(a.data_root, train=True, download=True)
x = torch.stack([torchvision.transforms.functional.to_tensor(ds[i][0]) for i in range(8)])

ratios = [0.5, 0.75, 0.9]
rows = [("original", x)]
for r in ratios:
    p = patchify(x, patch)
    _, mask, _ = random_masking(p, r)
    rows.append((f"{int(r * 100)}% masked", unpatchify(torch.where(mask[..., None] > 0, 0.5, p), patch, 3)))
fig, axes = plt.subplots(len(rows), len(x), figsize=(len(x) + 1, len(rows)))
for i, (name, imgs) in enumerate(rows):
    for j in range(len(x)):
        axes[i, j].imshow(imgs[j].permute(1, 2, 0), interpolation="nearest")
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
    axes[i, 0].set_ylabel(name, fontsize=8)
fig.suptitle(f"MAE random masking ({patch}x{patch} patches; paper uses 75%)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{a.out}/masking.png", dpi=150)
