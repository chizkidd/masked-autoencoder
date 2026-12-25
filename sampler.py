"""Sampler: turn a trained model into qualitative outputs.

For a masked autoencoder "sampling" means reconstruction: hide most of an
image, ask the model to fill it back in, and return the masked input and the
reconstruction so they can be inspected side by side.
"""

import torch

from process import patchify, unpatchify


class Sampler:
    def __init__(self, process):
        self.process = process

    @torch.no_grad()
    def reconstruct(self, model, imgs, mask_ratio=None):
        """Return (masked_input, reconstruction) images in the input's value space.

        ``reconstruction`` keeps the visible patches untouched and only fills the
        masked positions with the model's prediction.
        """
        model.eval()
        p = self.process
        mr = p.mask_ratio if mask_ratio is None else mask_ratio
        pred, mask, _ = model(imgs, mr)

        target = patchify(imgs, p.patch_size)
        if p.norm_pix_loss:  # undo per-patch normalization so pixels are comparable
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            pred = pred * (var + 1.0e-6) ** 0.5 + mean

        mask_e = mask.unsqueeze(-1)  # (N, L, 1), 1 = masked
        masked_patches = target * (1 - mask_e)
        filled_patches = target * (1 - mask_e) + pred * mask_e
        masked = unpatchify(masked_patches, p.patch_size, p.in_chans)
        recon = unpatchify(filled_patches, p.patch_size, p.in_chans)
        return masked, recon
