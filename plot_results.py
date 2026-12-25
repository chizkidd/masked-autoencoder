"""Redraw the pretraining figures from results/. Run: python plot_results.py (needs matplotlib and pillow)"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

rows = {int(r["epoch"]): r for r in csv.DictReader(open("results/pretrain.csv"))}  # later rows win after a resume
ep = sorted(rows)
val = [e for e in ep if rows[e]["val_metric"]]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(ep, [float(rows[e]["loss"]) for e in ep], label="train")
ax.plot(val, [float(rows[e]["val_metric"]) for e in val], "o-", ms=3, label="validation reconstruction")
ax.set(title="MAE pretraining on CIFAR-10, ViT-B, 200 epochs", xlabel="epoch", ylabel="masked-patch loss")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/pretrain_loss.png", dpi=150)
im = Image.open("results/recon_epoch0200.png")
im.resize((im.width * 4, im.height * 4), Image.NEAREST).save("figures/reconstructions.png")

fig, ax = plt.subplots(figsize=(6, 3.5))
for name, label in (("finetune", "fine-tune (pretrained)"), ("scratch", "from scratch"), ("linprobe", "linear probe")):
    r = {int(x["epoch"]): x for x in csv.DictReader(open(f"results/{name}.csv"))}
    pts = [(e, 100 * float(r[e]["val_metric"])) for e in sorted(r) if r[e]["val_metric"]]
    ax.plot(*zip(*pts), label=f"{label}: {pts[-1][1]:.1f}%")
ax.set(title="CIFAR-10 test accuracy, ViT-B", xlabel="epoch", ylabel="top-1 accuracy (%)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/accuracy.png", dpi=150)
