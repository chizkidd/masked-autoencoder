# ViT + MAE
A PyTorch implementation of [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) (He et al., 2022) on CIFAR: a ViT-Base MAE pre-trained by masked reconstruction, then fine-tuned, linearly probed, and compared with a supervised from-scratch baseline. Includes mask visualizations and reconstruction demos.

## What matches the paper

| Component | Here | Paper / official code |
|---|---|---|
| Encoder / decoder | ViT-Base (768 dims, 12 blocks, 12 heads) and an 8-block, 512-dim, 16-head decoder; 111M params in total (checked by `--test`). `--arch vit_small / vit_tiny` for smaller runs | Sec. 3 and 4, App. A.1 |
| Asymmetric design | encoder sees only the 25% visible patches, mask tokens enter after the encoder, class token, fixed 2D sin-cos position embeddings, Xavier init, LayerNorm eps 1e-6 | Sec. 3 |
| Objective | MSE on masked patches only, per-patch normalized targets (`--norm_pix_loss 1`), 75% masking | Sec. 3, 4 |
| Pre-training recipe | AdamW (0.9, 0.95), wd 0.05 (not on bias / norm), `lr = 1.5e-4 * batch / 256`, cosine schedule, warmup 5% of epochs, RandomResizedCrop(0.2 to 1) + flip | App. A.1, Tab. 8 |
| Fine-tuning recipe | avg-pool head + LayerNorm, **layer-wise lr decay 0.65**, drop path 0.1, mixup 0.8, cutmix 1.0, label smoothing 0.1, RandAugment(9), random erasing 0.25, AdamW (0.9, 0.999) wd 0.05, `blr 5e-4`, warmup 5 | App. A.1, Tab. 9; `blr` and layer decay follow the authors' released `FINETUNE.md` for ViT-B (the appendix lists 1e-3 and 0.75) |
| Linear probing | frozen encoder, class token, BatchNorm(affine=False) + Linear, **LARS**, `blr 0.1`, wd 0, no mixup | App. A.1, Tab. 10 |
| Supervised baseline | same ViT from scratch: `blr 1e-4`, wd 0.3, 300 epochs, fine-tuning augmentations | App. A.2, Tab. 11 (two differences below) |

## What differs from the paper (on purpose)

- **Scale.** CIFAR 32x32 images with 4x4 patches (64 tokens) instead of ImageNet 224x224 with 16x16 patches (196 tokens). Pre-training defaults to 200 epochs instead of 800, at batch 256 instead of 4096.
- Every mode runs at batch 256 (the paper uses 4096 for pre-training, 1024 for fine-tuning, 16384 for linear probing and 4096 from scratch), with the learning rate scaled to match.
- The from-scratch baseline uses AdamW betas (0.9, 0.999) and no weight averaging. Table 11 lists (0.9, 0.95) and an EMA of 0.9999 (`--ema` turns averaging on; beta2 is fixed per mode). The reported 92.8% was measured without either.
- Pre-training applies no weight decay to the class and mask tokens. The official code decays both there, and exempts the class token only in fine-tuning.
- Fine-tuning anneals the learning rate to 0; the official script stops at 1e-6 (`--min_lr 1e-6` matches it).
- RandAugment is torchvision's `RandAugment(2, 9)` rather than timm's `rand-m9-mstd0.5-inc1`, and the same recipe values are used at 32px, where `RandomResizedCrop(0.08)` is aggressive. Tune `--min_crop_scale` if fine-tuning underperforms.
- bf16 autocast on GPU (the official code uses fp16 AMP).

## Results

**Compute and cost:** one NVIDIA L4 on Modal per run, about 11.9 training hours across the four runs, about $10 including CPU, memory and test runs (billed, December 2026).

ViT-B on CIFAR-10, one Modal L4 per run, one seed each. Accuracy is top-1 on the test set at the final epoch.

| Recipe | Epochs | Test accuracy | GPU time |
|---|---|---|---|
| Fine-tune the pretrained encoder | 100 (after 200 pretraining) | **93.5%** | 2.1 h (plus pretraining) |
| From scratch, same model | 300 | 92.8% | 6.3 h |
| Linear probe on the frozen encoder | 90 (after 200 pretraining) | 74.0% | 0.5 h |

Fine-tuning finished 0.7 points ahead of training from scratch. That is a small margin from a single seed, so read it as "at least as good, in less total GPU time" rather than a measured gain. The paper pretrains far longer on a much larger dataset.

![Accuracy](figures/accuracy.png)

Pretraining reached a final validation reconstruction loss of 0.443.

![Pretraining loss](figures/pretrain_loss.png)

Rows: original, masked input (75%), reconstruction, for validation images after 200 epochs. The reconstruction keeps the visible patches and restores each hidden patch with that patch's true mean and variance (the model predicts normalized pixels), so it looks better than a prediction from the visible patches alone would.

![Reconstructions](figures/reconstructions.png)

`results/recon_mask10.png` to `results/recon_mask90.png` show the same eight images with 10% to 90% of the patches hidden, in the same layout at original size. All come from the one model pretrained at 75% masking, and a patch hidden at one ratio stays hidden at every higher one.

Random masking at different ratios (no model).

![Masking](figures/masking.png)

`python plot_results.py` redraws the results from `results/`; `python figures.py` redraws the masking figure.

## Usage

```bash
pip install -r requirements.txt

python train.py --test                          # correctness suite (CPU, no download)
python train.py --bench 20                      # s/step and projected cost on this GPU

# 1. self-supervised pre-training (resumable; stops cleanly at the time budget)
python train.py --mode pretrain --epochs 200 --sample_every 25 --time_budget_hours 6 \
    --checkpoint /vol/mae/pretrain.pt --sample_dir /vol/mae/samples --metrics_csv /vol/mae/pretrain.csv

# 2. fine-tune the pretrained encoder / linear-probe it / train the baseline from scratch
python train.py --mode finetune --pretrained /vol/mae/pretrain.pt --checkpoint /vol/mae/ft.pt   --metrics_csv /vol/mae/ft.csv
python train.py --mode linprobe --pretrained /vol/mae/pretrain.pt --checkpoint /vol/mae/lp.pt   --metrics_csv /vol/mae/lp.csv
python train.py --mode scratch                                    --checkpoint /vol/mae/scratch.pt --metrics_csv /vol/mae/scratch.csv

# 3. reconstructions of the same images at 50 / 75 / 90% masking
python train.py --mode visualize --checkpoint /vol/mae/pretrain.pt --viz_mask_ratios 0.5,0.75,0.9
```

Hyper-parameters default to the recipe of the chosen `--mode`; every one can be overridden (`python train.py --help`). Rows in the reconstruction images are: original, masked input, reconstruction.

## Modal runs

`modal_app.py` is a thin execution layer around `train.py` (pinned image, local source packaged
in, named Volume `masked-autoencoder` mounted at `/vol`, `volume.commit()` every 5 minutes and when the
run ends, `volume.reload()` before reads). Install the CLI (`pip install modal`) and authenticate
(`modal token new`), then:

```bash
modal run modal_app.py::preflight                              # no GPU: imports, versions, volume check
# GPU is chosen by env var: MODAL_GPU=A100 modal run ... (default L4)
modal run modal_app.py::smoke                        # tiny pretrain, then resume it from the Volume
modal run modal_app.py::bench    --steps 20           # measured s/step and projected cost
modal run modal_app.py::train    --mode pretrain --epochs 200 --time-budget-hours 6
modal run modal_app.py::evaluate --mode finetune --pretrained /vol/runs/mae/pretrain.pt
modal run modal_app.py::visualize --ratios 0.1,0.5,0.9    # no GPU: reconstructions from the pretrain checkpoint
# evaluate stops after 3 hours, so the 300-epoch from-scratch baseline goes through train
modal run modal_app.py::train    --mode scratch --epochs 300 --time-budget-hours 8
```

Checkpoints, samples, metrics and dataset caches live under `/vol`.

## Repository Structure

```
masked-autoencoder/
├── train.py          # CLI: pretrain / finetune / linprobe / scratch / visualize, resume, --bench, --test
├── modal_app.py      # Modal execution layer: preflight / smoke / bench / train / evaluate
├── model.py          # ViT encoder/decoder MAE + classification heads (sin-cos pos-embeds)
├── process.py        # patchify / unpatchify, random masking, masked-reconstruction loss
├── sampler.py        # reconstruct masked images for qualitative inspection
├── utils.py          # paths, seeding, EMA, param groups (layer decay), LARS, mixup/cutmix, CSV, atomic save
├── plot_results.py   # redraws the result figures from results/
├── figures.py        # draws the masking figure (no model needed)
├── results/          # per-epoch CSVs, the final reconstruction grid, and grids at nine mask ratios
├── figures/          # images shown above
├── requirements.txt
└── .github/workflows/ci.yml
```

## References

```bibtex
@inproceedings{
    he2022mae,
    title={Masked Autoencoders Are Scalable Vision Learners},
    author={Kaiming He and Xinlei Chen and Saining Xie and Yanghao Li and Piotr Dollár and Ross Girshick},
    booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year={2022},
    url={https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html}
}
```
