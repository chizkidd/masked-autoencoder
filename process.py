"""Forward process: patch operations, random masking, and the reconstruction loss.

This file is intentionally model-agnostic. It only deals with how an image is
turned into a sequence of patches, how part of that sequence is hidden, and how
the difference between a prediction and the (hidden) target is scored. Swapping
the paper for a different masked / generative objective only touches this file.
"""

import torch


def patchify(imgs, patch_size):
    """(N, C, H, W) image -> (N, L, patch_size**2 * C) sequence of flat patches."""
    p = patch_size
    n, c, h, w = imgs.shape
    assert h % p == 0 and w % p == 0, "image size must be divisible by patch_size"
    gh, gw = h // p, w // p
    x = imgs.reshape(n, c, gh, p, gw, p)
    x = torch.einsum("nchpwq->nhwpqc", x)
    return x.reshape(n, gh * gw, p * p * c)


def unpatchify(x, patch_size, channels):
    """(N, L, patch_size**2 * C) sequence -> (N, C, H, W) image."""
    p = patch_size
    n, length, _ = x.shape
    g = int(round(length ** 0.5))
    assert g * g == length, "number of patches must be a perfect square"
    x = x.reshape(n, g, g, p, p, channels)
    x = torch.einsum("nhwpqc->nchpwq", x)
    return x.reshape(n, channels, g * p, g * p)


def random_masking(x, mask_ratio):
    """Per-sample random shuffle, keep the first (1 - mask_ratio) fraction.

    x: (N, L, D) patch embeddings (no class token).
    Returns the kept embeddings, a binary mask (1 = removed) over the full
    sequence, and the indices needed to restore the original ordering.
    """
    n, length, d = x.shape
    len_keep = max(1, int(length * (1 - mask_ratio)))
    noise = torch.rand(n, length, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, d))
    mask = torch.ones(n, length, device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return x_masked, mask, ids_restore


class Process:
    """Bundles the masking configuration and the masked-reconstruction loss."""

    def __init__(self, patch_size, in_chans, mask_ratio=0.75, norm_pix_loss=True):
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss

    def target(self, imgs):
        target = patchify(imgs, self.patch_size)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5
        return target

    def loss(self, imgs, pred, mask):
        """Mean squared error, averaged over removed patches only."""
        target = self.target(imgs)
        per_patch = ((pred - target) ** 2).mean(dim=-1)
        return (per_patch * mask).sum() / mask.sum()
