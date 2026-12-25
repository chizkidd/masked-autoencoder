"""Model: a Vision Transformer encoder/decoder used as a masked autoencoder (He et al., 2022).

Mirrors the official implementation: an asymmetric design where the encoder sees
only the visible patches, a lightweight decoder (default: 8 blocks, 512 dims, 16
heads) reconstructs pixels from the encoder output plus mask tokens, fixed 2D
sine-cosine position embeddings, a class token, Xavier initialization, and
LayerNorm with eps=1e-6. The same encoder doubles as a classification backbone
(``head_mode``):

* ``"finetune"`` - global average pooling over patch tokens -> LayerNorm -> Linear
  (the paper's end-to-end fine-tuning / from-scratch baseline head).
* ``"linprobe"`` - class token -> BatchNorm1d(affine=False) -> Linear
  (the paper's linear probing head).

ARCHS lists the standard ViT sizes (ViT-Base is what the paper uses).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from process import random_masking

ARCHS = {
    "vit_base": dict(embed_dim=768, depth=12, num_heads=12,
                     decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16),
    "vit_small": dict(embed_dim=384, depth=12, num_heads=6,
                      decoder_embed_dim=256, decoder_depth=4, decoder_num_heads=8),
    "vit_tiny": dict(embed_dim=192, depth=12, num_heads=3,
                     decoder_embed_dim=96, decoder_depth=4, decoder_num_heads=3),
}


# --------------------------------------------------------------------------- #
# Fixed 2D sine-cosine positional embeddings (as in the paper).
# --------------------------------------------------------------------------- #
def _sincos_1d(dim, pos):
    omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
    omega = 1.0 / (10000 ** omega)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D sincos"
    grid = np.meshgrid(np.arange(grid_size, dtype=np.float32), np.arange(grid_size, dtype=np.float32))
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb = np.concatenate([_sincos_1d(embed_dim // 2, grid[0]), _sincos_1d(embed_dim // 2, grid[1])], axis=1)
    if cls_token:
        emb = np.concatenate([np.zeros([1, embed_dim]), emb], axis=0)
    return emb


# --------------------------------------------------------------------------- #
# Transformer building blocks.
# --------------------------------------------------------------------------- #
def _ln(dim):
    return nn.LayerNorm(dim, eps=1e-6)


class DropPath(nn.Module):
    """Stochastic depth (per-sample), used by the fine-tuning recipe."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.norm1, self.attn = _ln(dim), Attention(dim, num_heads)
        self.norm2, self.mlp = _ln(dim), Mlp(dim, int(dim * mlp_ratio))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)


# --------------------------------------------------------------------------- #
# Masked autoencoder.
# --------------------------------------------------------------------------- #
class MAE(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=768, depth=12, num_heads=12,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0,
                 num_classes=10, head_mode="finetune", drop_path=0.0):
        super().__init__()
        assert head_mode in ("finetune", "linprobe")
        self.patch_size, self.in_chans, self.head_mode = patch_size, in_chans, head_mode
        self.grid_size = img_size // patch_size

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", torch.zeros(1, num_patches + 1, embed_dim))  # fixed
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, dpr[i]) for i in range(depth)])
        self.norm = _ln(embed_dim)

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.register_buffer("decoder_pos_embed", torch.zeros(1, num_patches + 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_embed_dim, decoder_num_heads, mlp_ratio) for _ in range(decoder_depth)])
        self.decoder_norm = _ln(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans)

        if head_mode == "finetune":
            self.fc_norm = _ln(embed_dim)
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            self.head = nn.Sequential(nn.BatchNorm1d(embed_dim, affine=False, eps=1e-6),
                                      nn.Linear(embed_dim, num_classes))
        self._init_weights()

    def _init_weights(self):
        self.pos_embed.copy_(torch.from_numpy(
            get_2d_sincos_pos_embed(self.pos_embed.shape[-1], self.grid_size, cls_token=True)).float().unsqueeze(0))
        self.decoder_pos_embed.copy_(torch.from_numpy(
            get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.grid_size, cls_token=True)).float().unsqueeze(0))
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_layer)
        last = self.head[-1] if self.head_mode == "linprobe" else self.head
        nn.init.trunc_normal_(last.weight, std=0.01 if self.head_mode == "linprobe" else 2e-5)

    @staticmethod
    def _init_layer(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_encoder(self, imgs, mask_ratio):
        x = self.patch_embed(imgs) + self.pos_embed[:, 1:, :]
        if mask_ratio > 0:
            x, mask, ids_restore = random_masking(x, mask_ratio)
        else:
            mask, ids_restore = None, None
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        num_patches = ids_restore.shape[1]
        n_masked = num_patches + 1 - x.shape[1]
        mask_tokens = self.mask_token.repeat(x.shape[0], n_masked, 1).to(x.dtype)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1) + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        return self.decoder_pred(self.decoder_norm(x))[:, 1:, :]  # drop the class token

    def forward(self, imgs, mask_ratio=0.75):
        """Self-supervised path: returns (pred_patches, mask, ids_restore)."""
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        return self.forward_decoder(latent, ids_restore), mask, ids_restore

    def forward_features(self, imgs):
        """Unmasked encoder pass -> pooled feature (patch-token mean or class token)."""
        x = self.patch_embed(imgs) + self.pos_embed[:, 1:, :]
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        if self.head_mode == "finetune":
            return self.fc_norm(x[:, 1:, :].mean(dim=1))
        return self.norm(x)[:, 0]

    def classify(self, imgs):
        """Supervised path used for fine-tuning, linear probing and the from-scratch baseline."""
        return self.head(self.forward_features(imgs))
