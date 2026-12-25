"""Helpers: device / dataset-path detection, seeding, EMA, CSV logging, plotting."""

import csv
import os
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F


def bf16_native():
    """True only for GPUs with native bf16 (Ampere and newer). Recent PyTorch reports True on a T4
    through emulation, which is slow and memory hungry, so ask without emulation."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older PyTorch: fall back to the compute capability
        return torch.cuda.get_device_capability()[0] >= 8


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def detect_data_root(user_root=None):
    """Resolve a writable dataset directory, auto-detecting Colab / Kaggle."""
    if user_root:
        os.makedirs(user_root, exist_ok=True)
        return user_root
    for candidate in ("/kaggle/working/data", "/content/data"):
        if os.path.isdir(os.path.dirname(candidate)):
            os.makedirs(candidate, exist_ok=True)
            return candidate
    root = os.path.join(os.getcwd(), "data")
    os.makedirs(root, exist_ok=True)
    return root


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def denormalize(x, mean, std):
    mean = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return x * std + mean


class EMA:
    """Exponential moving average of model parameters (optional)."""

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state):
        self.shadow = {k: v.clone() for k, v in state.items()}

    @contextmanager
    @torch.no_grad()
    def apply(self, model):
        """Swap the EMA weights into the live model for evaluation/sampling, then restore the
        exact training weights and training flag afterwards."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        was_training = model.training
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield model
        finally:
            model.load_state_dict(backup, strict=True)
            model.train(was_training)


class CSVLogger:
    """Append-only CSV with a stable header (survives stop/resume)."""

    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = fieldnames
        if not path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row):
        if not self.path:
            return
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore").writerow(row)


def save_grid(rows, path):
    """Save a stack of image rows (each (B, C, H, W), already in [0, 1])."""
    import torchvision

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    grid = torch.cat([r.clamp(0, 1) for r in rows], dim=0)
    torchvision.utils.save_image(grid, path, nrow=rows[0].shape[0])


def enable_fast_matmul():
    """TF32 matmuls/convs: ~free speedup on Ampere GPUs (A10G/A100)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def git_sha():
    """Commit of the running code: git if available, else the GIT_SHA baked into the Modal image."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # no git binary (the Modal image): fall through to the env var
        sha = ""
    return sha or os.environ.get("GIT_SHA") or None


def run_tag(args):
    """Name of what this invocation does, so run records of different phases never collide."""
    if getattr(args, "bench", 0):
        return "bench"
    if getattr(args, "generate", False):
        return "generate"
    return str(getattr(args, "mode", None) or "train")


def write_run_metadata(args, out_dir, tag="run"):
    """Write config.<tag>.<utc>.json + environment.<tag>.<utc>.json (never overwrites an earlier run): git SHA, CLI args, dataset, seed,
    and library versions, so every artifact directory is self-describing."""
    import json
    import platform
    import subprocess

    os.makedirs(out_dir, exist_ok=True)
    stamp = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y%m%dT%H%M%S")
    sha = git_sha()
    cfg = {"git_sha": sha, "args": {k: v for k, v in vars(args).items()}}
    with open(os.path.join(out_dir, f"config.{tag}.{stamp}.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    }
    with open(os.path.join(out_dir, f"environment.{tag}.{stamp}.json"), "w") as f:
        json.dump(env, f, indent=2, default=str)


def atomic_save(obj, path):
    """Write-then-rename so a preempted container never leaves a corrupt checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Optimizer parameter groups (official util/lr_decay.py and util/misc.py)
# --------------------------------------------------------------------------- #
_NO_WD_NAMES = ("cls_token", "mask_token", "pos_embed", "decoder_pos_embed")


def _layer_id(name, num_layers):
    if name in ("cls_token", "pos_embed") or name.startswith("patch_embed"):
        return 0
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    return num_layers  # norm / fc_norm / head (decoder params are unused outside pretraining)


def param_groups(model, weight_decay, layer_decay=1.0, depth=12):
    """AdamW groups: no decay on bias / norm / tokens; optional layer-wise lr decay.

    ``lr_scale`` is multiplied into the scheduled lr by the training loop.
    """
    num_layers = depth + 1
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim == 1 or name in _NO_WD_NAMES or name.endswith(".bias")
        layer = _layer_id(name, num_layers) if layer_decay < 1.0 else 0
        scale = layer_decay ** (num_layers - layer) if layer_decay < 1.0 else 1.0
        key = (layer, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_decay else weight_decay, "lr_scale": scale}
        groups[key]["params"].append(p)
    return list(groups.values())


class LARS(torch.optim.Optimizer):
    """Layer-wise adaptive rate scaling, as used for linear probing (official util/lars.py)."""

    def __init__(self, params, lr=0.0, weight_decay=0.0, momentum=0.9, trust_coefficient=0.001):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                      trust_coefficient=trust_coefficient))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                dp = p.grad
                if p.ndim > 1:  # no weight decay / adaptation on biases
                    dp = dp.add(p, alpha=g["weight_decay"])
                    pn, un = torch.norm(p), torch.norm(dp)
                    q = torch.where(pn > 0.0, torch.where(un > 0, g["trust_coefficient"] * pn / un,
                                                          torch.ones_like(pn)), torch.ones_like(pn))
                    dp = dp.mul(q)
                state = self.state[p]
                mu = state.setdefault("mu", torch.zeros_like(p))
                mu.mul_(g["momentum"]).add_(dp)
                p.add_(mu, alpha=-g["lr"])


# --------------------------------------------------------------------------- #
# Mixup / CutMix with label smoothing (timm semantics, batch mode)
# --------------------------------------------------------------------------- #
def smooth_targets(y, num_classes, smoothing):
    off = smoothing / num_classes
    t = torch.full((y.shape[0], num_classes), off, device=y.device)
    t.scatter_(1, y[:, None], 1.0 - smoothing + off)
    return t


def mixup_cutmix(x, y, num_classes, mixup_alpha=0.8, cutmix_alpha=1.0, switch_prob=0.5, smoothing=0.1):
    """Return mixed images and soft targets. One lambda per batch, partner = flipped batch."""
    targets = smooth_targets(y, num_classes, smoothing)
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < switch_prob)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    if alpha <= 0:
        return x, targets
    lam = float(np.random.beta(alpha, alpha))
    if use_cutmix:
        h, w = x.shape[-2:]
        cut = np.sqrt(1.0 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = np.clip(cy - ch // 2, 0, h), np.clip(cy + ch // 2, 0, h)
        x0, x1 = np.clip(cx - cw // 2, 0, w), np.clip(cx + cw // 2, 0, w)
        x = x.clone()
        x[..., y0:y1, x0:x1] = x.flip(0)[..., y0:y1, x0:x1]
        lam = 1.0 - (y1 - y0) * (x1 - x0) / (h * w)  # correct for the clipped box
    else:
        x = lam * x + (1.0 - lam) * x.flip(0)
    return x, lam * targets + (1.0 - lam) * targets.flip(0)


def soft_target_cross_entropy(logits, targets):
    return torch.sum(-targets * F.log_softmax(logits.float(), dim=-1), dim=-1).mean()
