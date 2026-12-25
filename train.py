"""Entry point: CLI, training loop, checkpointing, sampling, eval, and --test.

Masked Autoencoders Are Scalable Vision Learners (He et al., 2022) on CIFAR.
One script, four recipes taken from the paper's appendix:

  * pretrain  - self-supervised masked reconstruction (75% masking, norm-pix loss).
  * finetune  - end-to-end fine-tuning of the pretrained encoder (layer-wise lr decay,
                drop path, mixup/cutmix, RandAugment, label smoothing, avg-pool head).
  * linprobe  - frozen encoder + BatchNorm + linear head trained with LARS.
  * scratch   - the same architecture trained from random init (supervised baseline).
  * (--mode visualize) reconstructions at several mask ratios.

  python train.py --test                                   # self-checks, seconds
  python train.py --bench 20                               # it/s and projected cost
  python train.py --mode pretrain --epochs 200 --checkpoint runs/mae.pt
  python train.py --mode finetune --pretrained runs/mae.pt --checkpoint runs/ft.pt
  python train.py --mode linprobe --pretrained runs/mae.pt --checkpoint runs/lp.pt
  python train.py --mode scratch  --checkpoint runs/scratch.pt
"""

import argparse
import math
import os
import random
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import utils
from model import ARCHS, MAE
from process import Process, patchify, random_masking, unpatchify
from sampler import Sampler

_SAMPLE_CACHE = {}

DATASET_STATS = {
    "cifar10":       ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100":      ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "tiny_imagenet": ((0.4802, 0.4481, 0.3975), (0.2301, 0.2264, 0.2256)),
    "imagenet":      ((0.485,  0.456,  0.406 ), (0.229,  0.224,  0.225 )),
    "fake":          ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}

DATASET_IMG_CFG = {
    "cifar10":       dict(img_size=32,  patch_size=4),
    "cifar100":      dict(img_size=32,  patch_size=4),
    "tiny_imagenet": dict(img_size=64,  patch_size=8),
    "imagenet":      dict(img_size=224, patch_size=16),
    "fake":          dict(img_size=32,  patch_size=4),
}

# (train-set size, number of classes) per dataset, used by --bench instead of hardcoded values.
DATASET_INFO = {
    "cifar10":       (50000, 10),
    "cifar100":      (50000, 100),
    "tiny_imagenet": (100000, 200),
    "imagenet":      (1281167, 1000),
    "fake":          (1024, 10),
}

CSV_FIELDS = ["epoch", "step", "loss", "lr", "val_metric", "metric_name", "seconds"]

# Recipes from the paper (Tables 8-11 and the official PRETRAIN/FINETUNE/LINPROBE docs).
# "scratch" departs from Table 11: beta2 is 0.999 (paper: 0.95) and EMA is off unless --ema is passed.
# `epochs` here is what fits a small budget; the paper uses 800 / 100 / 90 / 300.
MODE_DEFAULTS = {
    "pretrain": dict(blr=1.5e-4, weight_decay=0.05, beta2=0.95, layer_decay=1.0, drop_path=0.0,
                     warmup_epochs=None, epochs=200, aug=False),
    "finetune": dict(blr=5e-4, weight_decay=0.05, beta2=0.999, layer_decay=0.65, drop_path=0.1,
                     warmup_epochs=5, epochs=100, aug=True),
    "scratch": dict(blr=1e-4, weight_decay=0.3, beta2=0.999, layer_decay=1.0, drop_path=0.1,
                    warmup_epochs=20, epochs=300, aug=True),
    "linprobe": dict(blr=0.1, weight_decay=0.0, beta2=0.999, layer_decay=1.0, drop_path=0.0,
                     warmup_epochs=10, epochs=90, aug=False),
}


def float_tuple(s):
    return tuple(float(x) for x in str(s).split(",") if x != "")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="MAE pretraining / fine-tuning / linear probing.")
    p.add_argument("--mode", default="pretrain", choices=["pretrain", "finetune", "linprobe", "scratch", "visualize"], help="visualize only works with a pretrain checkpoint")
    # data & run
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "tiny_imagenet", "imagenet", "fake"])
    p.add_argument("--epochs", type=int, default=None, help="Default depends on --mode (200/100/90/300).")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit_batches", type=int, default=0, help="cap batches/epoch (0 = all)")
    p.add_argument("--amp", default="auto", choices=["auto", "none", "bf16"])
    # optim (None = recipe default for the mode; lr = blr * batch_size / 256)
    p.add_argument("--blr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--layer_decay", type=float, default=None)
    p.add_argument("--warmup_epochs", type=int, default=None)
    p.add_argument("--min_lr", type=float, default=0.0)
    p.add_argument("--ema", action="store_true", help="Not in the paper; keeps an EMA copy of the weights.")
    p.add_argument("--ema_decay", type=float, default=0.9999)
    # model (paper: ViT-Base encoder, 8x512 decoder)
    p.add_argument("--arch", default="vit_base", choices=sorted(ARCHS))
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--patch_size", type=int, default=None)
    for k in ("embed_dim", "depth", "num_heads", "decoder_embed_dim", "decoder_depth", "decoder_num_heads"):
        p.add_argument(f"--{k}", type=int, default=None, help="override --arch")
    p.add_argument("--mask_ratio", type=float, default=0.75)
    p.add_argument("--norm_pix_loss", type=int, default=1, help="1 = per-patch normalized target")
    p.add_argument("--drop_path", type=float, default=None)
    # fine-tune / scratch augmentation (paper: mixup 0.8, cutmix 1.0, smoothing 0.1, reprob 0.25, RandAug 9)
    p.add_argument("--mixup", type=float, default=0.8)
    p.add_argument("--cutmix", type=float, default=1.0)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--reprob", type=float, default=0.25)
    p.add_argument("--randaug_magnitude", type=int, default=9)
    p.add_argument("--min_crop_scale", type=float, default=None,
                   help="RandomResizedCrop lower bound (paper: 0.2 pretrain, 0.08 fine-tune).")
    # io / eval
    p.add_argument("--data_root", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--save_every", type=int, default=5, help="Epochs between checkpoints (final one always saved).")
    p.add_argument("--pretrained", default=None, help="MAE checkpoint whose encoder initializes finetune/linprobe")
    p.add_argument("--sample_dir", default="samples")
    p.add_argument("--metrics_csv", default="metrics.csv")
    p.add_argument("--sample_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--eval_batches", type=int, default=0, help="cap eval batches (0 = all)")
    p.add_argument("--viz_mask_ratios", type=float_tuple, default=(0.5, 0.75, 0.9))
    # budget
    p.add_argument("--time_budget_hours", type=float, default=0.0,
                   help="Stop cleanly (checkpoint saved) after this much wall-clock time; 0 = no limit.")
    p.add_argument("--bench", type=int, default=0, help="Time N training steps, print projected cost, exit.")
    p.add_argument("--price_per_hour", type=float, default=1.10)
    # accepted for CLI compatibility with the generic framework (unused for MAE)
    p.add_argument("--fid_num_samples", type=int, default=0)
    p.add_argument("--fid_batch_size", type=int, default=0)
    p.add_argument("--test", action="store_true", help="run built-in correctness checks and exit")
    return p


def parse_args(argv=None):
    return resolve_args(build_parser().parse_args(argv))


def resolve_args(args):
    """Fill every None from the paper's recipe for ``args.mode`` and the chosen architecture."""
    d = MODE_DEFAULTS["pretrain" if args.mode == "visualize" else args.mode]
    for k in ("blr", "weight_decay", "layer_decay", "drop_path", "warmup_epochs", "epochs"):
        if getattr(args, k) is None:
            setattr(args, k, d[k])
    for k, v in DATASET_IMG_CFG[args.dataset].items():
        if getattr(args, k) is None:  # dataset wins over arch defaults
            setattr(args, k, v)
    if args.warmup_epochs is None:  # pretrain: 40 of 800 in the paper = 5%
        args.warmup_epochs = max(1, round(0.05 * args.epochs))
    for k, v in ARCHS[args.arch].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.beta2 = d["beta2"]
    args.aug = d["aug"]
    if args.min_crop_scale is None:
        args.min_crop_scale = 0.2 if args.mode == "pretrain" else 0.08
    if args.amp == "auto":
        args.amp = "bf16" if utils.bf16_native() else "none"  # no bf16 (e.g. T4): plain fp32, slower but correct
    args.lr = args.blr * args.batch_size / 256
    if args.img_size % args.patch_size != 0:
        raise ValueError(f"img_size ({args.img_size}) must be divisible by patch_size ({args.patch_size})")
    n_patches = (args.img_size // args.patch_size) ** 2
    if n_patches < 16:
        raise ValueError(
            f"only {n_patches} patches (img_size={args.img_size}, patch_size={args.patch_size}): "
            f"75% masking leaves {int(n_patches * 0.25)} visible tokens. "
            f"MAE needs ≥16 patches to be meaningful."
        )
    return args


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def build_transforms(args):
    """Train: random crop/flip (+aug). Val: deterministic resize + center crop so variable-size
    images (ImageNet, Tiny ImageNet) collate at the configured resolution."""
    import torchvision.transforms as T

    bic = T.InterpolationMode.BICUBIC
    mean, std = DATASET_STATS[args.dataset]
    norm = T.Normalize(mean, std)
    tf = [T.RandomResizedCrop(args.img_size, scale=(args.min_crop_scale, 1.0), interpolation=bic),
          T.RandomHorizontalFlip()]
    if args.aug:
        tf.append(T.RandAugment(num_ops=2, magnitude=args.randaug_magnitude))
    tf += [T.ToTensor(), norm]
    if args.aug and args.reprob > 0:
        tf.append(T.RandomErasing(p=args.reprob, value="random"))
    train_tf = T.Compose(tf)
    val_tf = T.Compose([T.Resize(args.img_size, interpolation=bic), T.CenterCrop(args.img_size),
                        T.ToTensor(), norm])
    return train_tf, val_tf


def build_dataset(args):
    import torchvision

    root = utils.detect_data_root(args.data_root)
    train_tf, val_tf = build_transforms(args)
    _, num_classes = DATASET_INFO[args.dataset]

    if args.dataset in ("cifar10", "cifar100"):
        cls = torchvision.datasets.CIFAR10 if args.dataset == "cifar10" else torchvision.datasets.CIFAR100
        train_ds = cls(root, train=True, download=True, transform=train_tf)
        val_ds   = cls(root, train=False, download=True, transform=val_tf)
    elif args.dataset in ("tiny_imagenet", "imagenet"):
        sub = "tiny-imagenet-200" if args.dataset == "tiny_imagenet" else "imagenet"
        train_ds = torchvision.datasets.ImageFolder(f"{root}/{sub}/train", transform=train_tf)
        val_ds   = torchvision.datasets.ImageFolder(f"{root}/{sub}/val",   transform=val_tf)
    elif args.dataset == "fake":
        mk = lambda tfm: torchvision.datasets.FakeData(size=1024, image_size=(3, args.img_size, args.img_size),  # noqa: E731
                                                       num_classes=num_classes, transform=tfm)
        train_ds, val_ds = mk(train_tf), mk(val_tf)
    else:
        raise ValueError(f"unsupported dataset: {args.dataset}")
    cuda = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              drop_last=True, pin_memory=cuda, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=cuda, persistent_workers=args.num_workers > 0)
    return train_loader, val_loader, num_classes


# --------------------------------------------------------------------------- #
# Model / optimizer
# --------------------------------------------------------------------------- #
def build_model(args, num_classes):
    return MAE(
        img_size=args.img_size, patch_size=args.patch_size, in_chans=3,
        embed_dim=args.embed_dim, depth=args.depth, num_heads=args.num_heads,
        decoder_embed_dim=args.decoder_embed_dim, decoder_depth=args.decoder_depth,
        decoder_num_heads=args.decoder_num_heads, num_classes=num_classes,
        head_mode="linprobe" if args.mode == "linprobe" else "finetune", drop_path=args.drop_path,
    )


def build_optimizer(model, args):
    if args.mode == "linprobe":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
        group = {"params": list(model.head.parameters()), "weight_decay": args.weight_decay, "lr_scale": 1.0}
        return utils.LARS([group], lr=args.lr, weight_decay=args.weight_decay)
    groups = utils.param_groups(model, args.weight_decay, args.layer_decay, args.depth)
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2))


def lr_at(args, step, steps_per_epoch):
    """Per-step linear warmup then half-cycle cosine (official ``adjust_learning_rate``)."""
    epoch = step / max(steps_per_epoch, 1)
    if epoch < args.warmup_epochs:
        return args.lr * epoch / max(args.warmup_epochs, 1e-8)
    progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1e-8)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)


CKPT_KEYS = ("mode", "dataset", "arch", "patch_size", "mask_ratio", "norm_pix_loss", "img_size")


def _check_ckpt_args(ckpt, args, context):
    """Refuse to resume a checkpoint saved under a different mode/dataset/architecture."""
    saved = ckpt.get("args")
    if not saved:
        return
    diffs = {k: (saved[k], getattr(args, k, None)) for k in CKPT_KEYS
             if k in saved and hasattr(args, k) and saved[k] != getattr(args, k)}
    if diffs:
        raise ValueError(f"Checkpoint {args.checkpoint} was saved with a different configuration ({context}): "
                         + ", ".join(f"{k}: saved={v[0]!r} current={v[1]!r}" for k, v in diffs.items()))


def load_pretrained_encoder(model, path):
    """Load encoder weights from an MAE checkpoint (decoder / heads are dropped).

    Tensors whose shape does not match the target model (e.g. fixed sin-cos ``pos_embed`` when the
    image size or patch size differs) are skipped and keep their freshly computed values; every
    other encoder tensor must load.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    weights = state.get("model", state)
    target = model.state_dict()
    skipped, encoder = [], {}
    for k, v in weights.items():
        if k.startswith(("decoder_", "mask_token", "head.", "fc_norm.")):
            continue
        if k in target and target[k].shape != v.shape:
            skipped.append(k)
            continue
        encoder[k] = v
    if skipped:
        print(f"[warn] skipped pretrained tensors with mismatched shapes (kept at init): {skipped}")
    result = model.load_state_dict(encoder, strict=False)
    missing = [k for k in result.missing_keys if k.startswith(("blocks.", "patch_embed", "cls_token"))]
    assert not missing, f"pretrained checkpoint is missing encoder weights: {missing[:5]}"
    return result


def compute_loss(model, process, x, y, args, num_classes):
    if args.mode == "pretrain":
        pred, mask, _ = model(x, args.mask_ratio)
        return process.loss(x, pred, mask)
    if args.mode == "linprobe":
        with torch.no_grad():
            feats = model.forward_features(x)
        return F.cross_entropy(model.head(feats).float(), y)
    if args.aug and (args.mixup > 0 or args.cutmix > 0):
        x, targets = utils.mixup_cutmix(x, y, num_classes, args.mixup, args.cutmix, 0.5, args.smoothing)
        return utils.soft_target_cross_entropy(model.classify(x), targets)
    return F.cross_entropy(model.classify(x).float(), y, label_smoothing=args.smoothing)


@torch.no_grad()
def evaluate(model, loader, process, device, mode, limit_batches=0, amp=False):
    """Reconstruction loss for pretrain; top-1 accuracy for classification.

    Returns (value, name). value is None when no metric can be produced, so the
    caller can warn and continue rather than crash.
    """
    if loader is None:
        return None, "none"
    was_training = model.training
    model.eval()
    ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp)
    if mode == "pretrain":
        total, n = 0.0, 0
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)  # same masks every eval -> comparable numbers
            for i, (x, _) in enumerate(loader):
                if limit_batches and i >= limit_batches:
                    break
                x = x.to(device)
                with ctx:
                    pred, mask, _ = model(x, process.mask_ratio)
                total += process.loss(x, pred.float(), mask).item()
                n += 1
        value, name = (total / n if n else None), "val_recon_loss"
    else:
        correct, total = 0, 0
        for i, (x, y) in enumerate(loader):
            if limit_batches and i >= limit_batches:
                break
            x, y = x.to(device), y.to(device)
            with ctx:
                correct += (model.classify(x).argmax(1) == y).sum().item()
            total += y.numel()
        value, name = (correct / total if total else None), "val_acc"
    model.train(was_training)
    return value, name

@torch.no_grad()
def sample(model, sampler, loader, device, path, mean, std, n=8, mask_ratio=None):
    key = id(loader)
    if key not in _SAMPLE_CACHE:
        x, _ = next(iter(loader))
        _SAMPLE_CACHE[key] = x[:n].cpu()
    x = _SAMPLE_CACHE[key].to(device)
    masked, recon = sampler.reconstruct(model, x, mask_ratio)
    den = lambda t: utils.denormalize(t.cpu(), mean, std)  # noqa: E731
    utils.save_grid([den(x), den(masked), den(recon)], path)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(args):
    _SAMPLE_CACHE.clear() 
    utils.set_seed(args.seed)
    device = utils.get_device()
    if device.type == "cuda":
        utils.enable_fast_matmul()
    train_loader, val_loader, num_classes = build_dataset(args)
    if len(train_loader) == 0:
        raise ValueError(f"train loader is empty (dataset={args.dataset}, batch_size={args.batch_size}); "
                         f"lower --batch_size or check --data_root")
    mean, std = DATASET_STATS[args.dataset]
    process = Process(args.patch_size, 3, args.mask_ratio, bool(args.norm_pix_loss))
    sampler = Sampler(process)
    model = build_model(args, num_classes).to(device)

    if args.mode in ("finetune", "linprobe") and args.pretrained:
        load_pretrained_encoder(model, args.pretrained)
        print(f"loaded pretrained encoder from {args.pretrained}")
    elif args.mode in ("finetune", "linprobe"):
        raise ValueError(f"--mode {args.mode} needs --pretrained <MAE checkpoint>; use --mode scratch "
                         f"for a randomly initialized baseline")

    optimizer = build_optimizer(model, args)
    ema = utils.EMA(model, args.ema_decay) if args.ema else None
    if args.amp == "bf16" and device.type == "cuda" and not utils.bf16_native():
        print("[warn] this GPU has no native bf16; running in fp32 instead.")
        args.amp = "none"
    amp = args.amp == "bf16"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"mode={args.mode} arch={args.arch} params={n_params / 1e6:.1f}M lr={args.lr:.2e} "
          f"epochs={args.epochs} amp={args.amp}")

    steps_per_epoch = min(len(train_loader), args.limit_batches) if args.limit_batches else len(train_loader)
    start_epoch, global_step = 0, 0
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        _check_ckpt_args(ckpt, args, context="resume")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ema and ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
        if "rng" in ckpt:
            torch.set_rng_state(ckpt["rng"].cpu())  # map_location=device moved it to the GPU
        if ckpt.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
        if ckpt.get("py_rng") is not None:  # mixup / cutmix draw from python's and numpy's generators
            random.setstate(ckpt["py_rng"])
            np.random.set_state(ckpt["np_rng"])
        start_epoch, global_step = ckpt["epoch"], ckpt["step"]
        print(f"resumed from {args.checkpoint} at epoch {start_epoch}")
        saved_total = (ckpt.get("args") or {}).get("epochs")
        if saved_total is not None and saved_total != args.epochs:
            print(f"[warn] resuming with --epochs {args.epochs} (checkpoint was started with {saved_total}): the "
                  f"cosine lr schedule is re-derived from the new total, so lr jumps at the resume point.")

    logger = utils.CSVLogger(args.metrics_csv, CSV_FIELDS)
    metrics, t_start = [], time.time()

    def save(epoch):
        if args.checkpoint:
            utils.atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "ema": ema.state_dict() if ema else None, "epoch": epoch,
                               "step": global_step, "args": vars(args), "rng": torch.get_rng_state(),
                               "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                              args.checkpoint)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        if args.mode == "linprobe":
            model.eval()
            model.head.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if args.limit_batches and i >= args.limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lr = lr_at(args, global_step, steps_per_epoch)
            set_lr(optimizer, lr)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = compute_loss(model, process, x, y, args, num_classes)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if ema:
                ema.update(model)
            running += loss.item()
            seen += 1
            global_step += 1

        avg_loss = running / max(1, seen)
        row = {"epoch": epoch + 1, "step": global_step, "loss": round(avg_loss, 6), "lr": round(lr, 8),
               "val_metric": "", "metric_name": "", "seconds": round(time.time() - t0, 2)}

        if args.eval_every and (epoch + 1) % args.eval_every == 0:
            with (ema.apply(model) if ema else nullcontext()):
                value, name = evaluate(model, val_loader, process, device, args.mode, args.eval_batches, amp)
            if value is None:
                print(f"[warn] eval requested but metric '{name}' unavailable; continuing.")
            else:
                row["val_metric"], row["metric_name"] = round(value, 6), name

        if args.sample_every and args.mode == "pretrain" and (epoch + 1) % args.sample_every == 0:
            with (ema.apply(model) if ema else nullcontext()):
                sample(model, sampler, val_loader, device, os.path.join(args.sample_dir, f"recon_epoch{epoch + 1:04d}.png"), mean, std)
            model.train()

        logger.log(row)
        metrics.append(row)
        print(f"epoch {epoch + 1}/{args.epochs}  loss {avg_loss:.4f}"
              + (f"  {row['metric_name']} {row['val_metric']}" if row["metric_name"] else "")
              + f"  ({row['seconds']}s)")

        out_of_time = args.time_budget_hours and (time.time() - t_start) / 3600 >= args.time_budget_hours
        if (epoch + 1) % max(args.save_every, 1) == 0 or epoch + 1 == args.epochs or out_of_time:
            save(epoch + 1)
        if out_of_time:
            print(f"Time budget of {args.time_budget_hours} h reached; stopped after epoch {epoch + 1}. "
                  f"Re-run the same command to resume.")
            break

    return {"model": model, "ema": ema, "optimizer": optimizer, "process": process, "sampler": sampler,
            "device": device, "args": args, "metrics": metrics}


def visualize(args):
    """Reconstructions of the same images at several mask ratios from a pretrained checkpoint."""
    if not args.checkpoint or not os.path.isfile(args.checkpoint):
        raise ValueError("--mode visualize requires --checkpoint <path to a pretrain checkpoint>")

    device = utils.get_device()
    _, val_loader, num_classes = build_dataset(args)
    mean, std = DATASET_STATS[args.dataset]
    process = Process(args.patch_size, 3, args.mask_ratio, bool(args.norm_pix_loss))
    model = build_model(args, num_classes).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    saved_mode = ckpt.get("args", {}).get("mode")
    if saved_mode is not None and saved_mode != "pretrain":
        raise ValueError(f"--mode visualize requires a *pretrain* checkpoint; {args.checkpoint} "
                         f"was saved in mode {saved_mode!r} (its decoder weights were never trained)")
    if not any(k.startswith("decoder_") for k in state):
        raise ValueError(f"--mode visualize expects a pretrain checkpoint with decoder_* weights; got {args.checkpoint}")
    model.load_state_dict(state, strict=False)
    ema = None
    if ckpt.get("ema") and ckpt.get("args", {}).get("ema"):
        ema = utils.EMA(model, ckpt["args"].get("ema_decay", 0.9999))
        ema.load_state_dict(ckpt["ema"])

    # pick the images before seeding: loading draws a random number, which gave the first ratio its own mask
    _SAMPLE_CACHE[id(val_loader)] = next(iter(val_loader))[0][:8].cpu()
    for r in args.viz_mask_ratios:
        path = os.path.join(args.sample_dir, f"recon_mask{int(r * 100)}.png")
        torch.manual_seed(args.seed)
        with (ema.apply(model) if ema else nullcontext()):
            sample(model, Sampler(process), val_loader, device, path, mean, std, n=8, mask_ratio=r)
        print(f"saved {path}  (rows: original / masked input / reconstruction)")


def bench(args):
    """Time a few training steps on random images and project the cost of the requested run."""
    utils.set_seed(args.seed)
    device = utils.get_device()
    if device.type == "cuda":
        utils.enable_fast_matmul()
    train_size, num_classes = DATASET_INFO[args.dataset]
    process = Process(args.patch_size, 3, args.mask_ratio, bool(args.norm_pix_loss))
    model = build_model(args, num_classes).to(device)
    optimizer = build_optimizer(model, args)
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=device)
    y = torch.randint(0, num_classes, (args.batch_size,), device=device)
    amp = args.amp == "bf16"
    model.train()
    warm = 3
    for i in range(args.bench + warm):
        if i == warm:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss = compute_loss(model, process, x, y, args, num_classes)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss.item()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.time() - t0) / args.bench
    spe = max(1, train_size // args.batch_size)
    hours = sec * spe * args.epochs / 3600
    print(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M  {sec:.3f} s/step  "
          f"({args.batch_size / sec:.0f} img/s)")
    print(f"Projected: {sec * spe:.0f} s/epoch, {hours:.2f} h for {args.epochs} epochs "
          f"= ${hours * args.price_per_hour:.2f} at ${args.price_per_hour}/h")


# --------------------------------------------------------------------------- #
# Built-in correctness checks (--test). CPU, synthetic data, no downloads.
# --------------------------------------------------------------------------- #
TINY = dict(img_size=16, patch_size=8, embed_dim=32, depth=2, num_heads=4,
            decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=4, num_classes=10)


def _tiny_setup(seed, **over):
    utils.set_seed(seed)
    cfg = {**TINY, **over}
    model = MAE(**cfg)
    process = Process(patch_size=8, in_chans=3, mask_ratio=0.75, norm_pix_loss=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0, betas=(0.9, 0.95))
    return model, process, optimizer


def _tiny_batches(seed, n_batches=3, bs=4):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(bs, 3, 16, 16, generator=g), torch.randint(0, 10, (bs,), generator=g))
            for _ in range(n_batches)]


def _train_steps(model, process, optimizer, batches, start, n):
    model.train()
    losses = []
    for i in range(n):
        x, _ = batches[(start + i) % len(batches)]
        pred, mask, _ = model(x, process.mask_ratio)
        loss = process.loss(x, pred, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def run_tests():
    try:
        # 0. default config is the paper's ViT-B MAE (~111M total, ~85M encoder)
        a = parse_args([])
        n = sum(p.numel() for p in build_model(a, 10).parameters())
        assert 105e6 < n < 118e6, f"default MAE has {n / 1e6:.1f}M params, expected ~111M"
        assert (a.mask_ratio, a.norm_pix_loss, a.blr, a.weight_decay, a.beta2) == (0.75, 1, 1.5e-4, 0.05, 0.95)
        assert (parse_args(["--mode", "finetune"]).layer_decay, parse_args(["--mode", "finetune"]).drop_path) == (0.65, 0.1)

        # 1. forward pass produces the right shapes
        model, process, _ = _tiny_setup(0)
        x = torch.randn(2, 3, 16, 16)
        pred, mask, ids = model(x, 0.75)
        assert pred.shape == (2, 4, 8 * 8 * 3), f"bad pred shape {tuple(pred.shape)}"
        assert mask.shape == (2, 4) and ids.shape == (2, 4) and int(mask.sum(1)[0]) == 3
        assert model.classify(x).shape == (2, 10), "classifier head shape mismatch"

        # 2. patchify / unpatchify round-trip, masking keeps exactly (1 - ratio) of the patches
        img = torch.randn(2, 3, 32, 32)
        assert torch.equal(unpatchify(patchify(img, 4), 4, 3), img)
        _, m, _ = random_masking(torch.randn(3, 64, 8), 0.75)
        assert (m.sum(1) == 48).all()

        # 3. loss decreases when overfitting a fixed batch
        model, process, opt = _tiny_setup(0)
        losses = _train_steps(model, process, opt, _tiny_batches(123, n_batches=1), 0, 40)
        assert sum(losses[-3:]) / 3 < sum(losses[:3]) / 3, "loss did not decrease"

        # 4. same seed -> identical losses
        m1, p1, o1 = _tiny_setup(0)
        l1 = _train_steps(m1, p1, o1, _tiny_batches(123), 0, 5)
        m2, p2, o2 = _tiny_setup(0)
        l2 = _train_steps(m2, p2, o2, _tiny_batches(123), 0, 5)
        assert max(abs(a_ - b_) for a_, b_ in zip(l1, l2)) < 1e-6, "runs not deterministic"

        # 5. checkpoint + resume reproduces continued training (real atomic save/load incl. RNG state)
        m, p, o = _tiny_setup(0)
        batches = _tiny_batches(123)
        _train_steps(m, p, o, batches, 0, 3)
        ckpt_path = "._test_resume.pt"
        utils.atomic_save({"model": m.state_dict(), "optimizer": o.state_dict(),
                           "rng": torch.get_rng_state()}, ckpt_path)
        cont = _train_steps(m, p, o, batches, 3, 3)
        m2, p2, o2 = _tiny_setup(0)
        ck = torch.load(ckpt_path, weights_only=False)
        m2.load_state_dict(ck["model"])
        o2.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        resumed = _train_steps(m2, p2, o2, _tiny_batches(123), 3, 3)
        os.remove(ckpt_path)
        assert max(abs(a_ - b_) for a_, b_ in zip(cont, resumed)) < 1e-5, "resume diverged"

        # 6. eval requested but no metric available -> None, no crash
        value, _ = evaluate(model, None, process, torch.device("cpu"), "pretrain")
        assert value is None, "missing-metric path should return None"

        # 7. dataset-path handling (Colab/Kaggle auto-detect / explicit)
        assert os.path.isdir(utils.detect_data_root(None))
        explicit = os.path.join(utils.detect_data_root(None), "_probe")
        assert os.path.isdir(utils.detect_data_root(explicit))

        # 8. fixed 2D sin-cos embedding: position (0,0) is [sin(0)..., cos(0)...] per axis
        from model import get_2d_sincos_pos_embed
        pe = get_2d_sincos_pos_embed(16, 4, cls_token=True)
        assert pe.shape == (17, 16) and np.allclose(pe[0], 0) and np.allclose(pe[1, :4], 0) and np.allclose(pe[1, 4:8], 1)
        assert not np.allclose(pe[1], pe[2]), "neighbouring positions must differ"

        # 9. layer-wise lr decay: scales grow with depth, 1-D params never decayed
        mdl = MAE(**TINY, head_mode="finetune")
        groups = utils.param_groups(mdl, 0.05, layer_decay=0.65, depth=2)
        scales = sorted({g["lr_scale"] for g in groups})
        assert scales[-1] == 1.0 and scales[0] < scales[1] < scales[-1], scales
        assert all(g["weight_decay"] == 0.0 for g in groups if g["params"][0].ndim == 1)
        assert sum(len(g["params"]) for g in groups) == len([p for p in mdl.parameters()])

        # 10. mixup / cutmix produce valid soft targets
        torch.manual_seed(0)
        xb, yb = torch.randn(8, 3, 16, 16), torch.randint(0, 10, (8,))
        for kw in (dict(mixup_alpha=0.8, cutmix_alpha=0.0), dict(mixup_alpha=0.0, cutmix_alpha=1.0)):
            xm, tm = utils.mixup_cutmix(xb, yb, 10, smoothing=0.1, **kw)
            assert xm.shape == xb.shape and torch.allclose(tm.sum(1), torch.ones(8), atol=1e-5)

        # 11. LARS moves weights and ignores zero gradients
        w = torch.nn.Parameter(torch.ones(4, 4))
        lars = utils.LARS([w], lr=0.1)
        w.grad = torch.zeros_like(w)
        lars.step()
        assert torch.equal(w.data, torch.ones(4, 4))
        w.grad = torch.ones_like(w)
        lars.step()
        assert not torch.equal(w.data, torch.ones(4, 4))

        # 12. fine-tune loads the encoder (not the decoder) and linprobe trains only the head
        pre, _, _ = _tiny_setup(1)
        path = "._test_pre.pt"
        utils.atomic_save({"model": pre.state_dict()}, path)
        ft = MAE(**TINY, head_mode="finetune")
        load_pretrained_encoder(ft, path)
        os.remove(path)
        assert torch.equal(ft.blocks[0].attn.qkv.weight, pre.blocks[0].attn.qkv.weight)
        assert not torch.equal(ft.decoder_blocks[0].attn.qkv.weight, pre.decoder_blocks[0].attn.qkv.weight)
        lp_args = parse_args(["--mode", "linprobe"])
        lp = MAE(**TINY, head_mode="linprobe")
        lp_args.depth = 2
        build_optimizer(lp, lp_args)
        lp.eval()
        lp.head.train()
        lp.head(lp.forward_features(xb[:, :, :16, :16]).detach()).sum().backward()
        assert lp.blocks[0].attn.qkv.weight.grad is None and lp.head[1].weight.grad is not None

        # 13. LR schedule: warmup -> peak -> cosine to min_lr (lr_at(0) == 0 is official warmup parity)
        sa = parse_args(["--epochs", "10", "--warmup_epochs", "2"])
        assert lr_at(sa, 0, 100) == 0 and abs(lr_at(sa, 200, 100) - sa.lr) < 1e-12 and lr_at(sa, 1000, 100) <= 1e-12

        # 14. visualize only accepts pretrain checkpoints (saved mode metadata, not decoder-key sniffing)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg32 = {**TINY, "img_size": 32, "patch_size": 8}
            pre_path = os.path.join(td, "pre.pt")
            ft_path = os.path.join(td, "ft.pt")
            utils.atomic_save({"model": MAE(**cfg32).state_dict(), "args": {"mode": "pretrain", "ema": False}}, pre_path)
            utils.atomic_save({"model": MAE(**cfg32, head_mode="finetune").state_dict(),
                               "args": {"mode": "finetune", "ema": False}}, ft_path)
            base = ["--mode", "visualize", "--dataset", "fake", "--img_size", "32", "--patch_size", "8",
                    "--arch", "vit_tiny", "--embed_dim", "32", "--depth", "2", "--num_heads", "4",
                    "--decoder_embed_dim", "32", "--decoder_depth", "1", "--decoder_num_heads", "4",
                    "--num_workers", "0", "--sample_dir", os.path.join(td, "s")]
            states, real_reconstruct = [], Sampler.reconstruct

            def spy(self, model, imgs, mask_ratio=None):
                states.append(torch.get_rng_state())
                return real_reconstruct(self, model, imgs, mask_ratio)

            Sampler.reconstruct = spy
            try:
                visualize(parse_args(base + ["--checkpoint", pre_path]))
            finally:
                Sampler.reconstruct = real_reconstruct
            assert len(states) == 3 and all(torch.equal(states[0], s) for s in states), \
                "every mask ratio must draw from the same random state, so masks are nested"
            try:
                visualize(parse_args(base + ["--checkpoint", ft_path]))
                raise AssertionError("visualize must reject a non-pretrain checkpoint")
            except ValueError as e:
                assert "pretrain" in str(e), str(e)

        # 15. EMA apply swaps weights in and restores the live model exactly (incl. training flag)
        em_model, _, _ = _tiny_setup(2)
        em_model.train()
        ema = utils.EMA(em_model, decay=0.5)
        before = {k: v.clone() for k, v in em_model.state_dict().items()}
        with ema.apply(em_model):
            inside = {k: v.clone() for k, v in em_model.state_dict().items()}
            assert all(torch.equal(inside[k], ema.shadow[k]) for k in inside)
        after = em_model.state_dict()
        assert all(torch.equal(after[k], before[k]) for k in after), "EMA apply must restore live weights"
        assert em_model.training, "EMA apply must restore the training flag"

        # 16. val transform resizes/center-crops variable-size images to the configured resolution
        from PIL import Image
        va = parse_args(["--dataset", "imagenet", "--mode", "finetune"])
        _, val_tf = build_transforms(va)
        out = val_tf(Image.fromarray(np.zeros((300, 500, 3), dtype=np.uint8)))
        assert tuple(out.shape) == (3, va.img_size, va.img_size), out.shape

        # 18. resume refuses a checkpoint from another mode/dataset; finetune without --pretrained is an error
        _a = parse_args(["--mode", "pretrain", "--dataset", "fake"])
        _b = parse_args(["--mode", "finetune", "--dataset", "fake"])
        try:
            _check_ckpt_args({"args": vars(_a)}, _b, context="resume")
            raise AssertionError("mode mismatch must raise ValueError")
        except ValueError as e:
            assert "mode" in str(e)
        _check_ckpt_args({"args": vars(_a)}, _a, context="resume")
        try:
            train(parse_args(["--mode", "finetune", "--dataset", "fake", "--epochs", "1"]))
            raise AssertionError("finetune without --pretrained must raise")
        except ValueError as e:
            assert "--pretrained" in str(e)

        # 19. metrics CSV epochs are 1-indexed (M3) and a changed --epochs on resume warns instead of being silent (M6)
        import csv as _csv, io as _io, contextlib as _cl, tempfile as _tf
        _dd = _tf.mkdtemp()
        _base = ["--mode", "pretrain", "--dataset", "fake", "--arch", "vit_tiny", "--patch_size", "8", "--depth", "2",
                 "--decoder_depth", "1", "--batch_size", "64", "--num_workers", "0", "--amp", "none",
                 "--warmup_epochs", "1", "--checkpoint", os.path.join(_dd, "c.pt"),
                 "--metrics_csv", os.path.join(_dd, "m.csv"), "--limit_batches", "1", "--sample_every", "0"]
        train(parse_args(_base + ["--epochs", "1"]))
        _rows = list(_csv.DictReader(open(os.path.join(_dd, "m.csv"))))
        assert _rows[0]["epoch"] == "1", f"CSV epoch must be 1-indexed, got {_rows[0]['epoch']}"
        _buf = _io.StringIO()
        with _cl.redirect_stdout(_buf):
            train(parse_args(_base + ["--epochs", "2"]))
        assert "re-derived" in _buf.getvalue(), "changed --epochs on resume must warn"

        # 20. stopping and resuming gives the same losses as an uninterrupted run, mixup/cutmix draws included
        def _losses(ck, *extra):
            return [r["loss"] for r in train(parse_args([
                "--mode", "scratch", "--dataset", "fake", "--arch", "vit_tiny", "--patch_size", "8", "--depth", "2",
                "--decoder_depth", "1", "--batch_size", "64", "--num_workers", "0", "--amp", "none", "--epochs", "3",
                "--warmup_epochs", "1", "--limit_batches", "3", "--eval_every", "0", "--metrics_csv", "",
                "--checkpoint", os.path.join(_dd, ck), *extra]))["metrics"]]
        _whole = _losses("whole.pt")
        _split = _losses("split.pt", "--time_budget_hours", "1e-9")  # stops after epoch 1
        assert len(_split) == 1, _split
        _split += _losses("split.pt")
        assert _whole == _split, f"resume is not exact: {_whole} vs {_split}"

        # 17b. run metadata files are written and parse back
        import json as _json, tempfile as _tf
        _d = _tf.mkdtemp()
        _check_git_sha_fallback()
        utils.write_run_metadata(parse_args([]), _d)
        assert "args" in _json.load(open(__import__("glob").glob(os.path.join(_d, "config.*.json"))[0]))
        assert _json.load(open(__import__("glob").glob(os.path.join(_d, "environment.*.json"))[0]))["torch"]

        # 17. pretrained encoder loading skips mismatched fixed pos_embed instead of crashing
        src_model, _, _ = _tiny_setup(3, img_size=16, patch_size=8)
        big = MAE(**{**TINY, "img_size": 32, "patch_size": 8})
        p_path = "._test_pos.pt"
        utils.atomic_save({"model": src_model.state_dict()}, p_path)
        load_pretrained_encoder(big, p_path)
        os.remove(p_path)
        assert torch.equal(big.blocks[0].attn.qkv.weight, src_model.blocks[0].attn.qkv.weight)
        assert big.pos_embed.shape[1] == (32 // 8) ** 2 + 1, "pos_embed must keep the target shape"
    except Exception as exc:  # noqa: BLE001 - surface a single clear reason
        import traceback
        traceback.print_exc()
        print(f"Check failed: {exc}")
        sys.exit(1)
    print("All checks passed.")


def _check_git_sha_fallback():
    """Without a git binary (as in the Modal image) the SHA must come from GIT_SHA."""
    import subprocess
    from unittest import mock
    with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("git")), \
            mock.patch.dict(os.environ, {"GIT_SHA": "abc123"}):
        assert utils.git_sha() == "abc123", "GIT_SHA must be used when git is missing"


def main():
    args = parse_args()
    if args.test:
        run_tests()
        return
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint)) if args.checkpoint else os.path.abspath(args.sample_dir)
    utils.write_run_metadata(args, run_dir, utils.run_tag(args))
    if args.bench:
        bench(args)
    elif args.mode == "visualize":
        visualize(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
