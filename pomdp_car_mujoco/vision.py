"""Lightweight Hybrid Vision Transformer (Conv Stem -> 2-Layer Pre-LN ViT).

Designed for low-resolution egocentric RGB frames (64x64 or 84x84, normalized
to [0, 1] in (C, H, W) format) in POMDP reinforcement learning:

    1. 2-Layer Conv2d Stem (stride=2 each, LayerNorm + GELU) downsamples the
       frame cleanly to an 8x8 spatial feature grid (64 patch tokens).
    2. Flattens to [B, 64, embed_dim], prepends a learnable [CLS] token, and
       adds learnable 2D positional embeddings [1, 65, embed_dim].
    3. Runs a 2-layer Pre-LN Transformer encoder (num_heads=4, GELU MLP).
    4. Pools the [CLS] token and projects to a compact embedding ``e_t`` of
       size ``embed_dim`` (64 or 128), returning both ``e_t`` and the
       last-layer attention weights ``[B, num_heads, 65, 65]`` for spatial
       attention heatmap visualization.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


class ChannelLayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D feature maps ``[B, C, H, W]``."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, H, W, C] -> LN -> [B, C, H, W]
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ViTPreLNBlock(nn.Module):
    """Standard Pre-LN Vision Transformer encoder block returning attention weights."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        hidden_dim = embed_dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.ln1(x)
        attn_out, attn_weights = self.attn(
            h,
            h,
            h,
            need_weights=return_attn,
            average_attn_weights=False,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, attn_weights


class HybridViTEncoder(nn.Module):
    """Compact Conv-Stem + 2-Layer Pre-LN Vision Transformer encoder.

    Args:
        in_channels: Input image channels (3 for RGB).
        image_size: Input frame height/width (64 or 84).
        embed_dim: Spatial ViT embedding & output ``e_t`` dimension (64 or 128).
        num_heads: Attention heads per ViT layer (default 4).
        num_layers: Number of Pre-LN ViT blocks (default 2).
        grid_size: Compact spatial grid side length ``int`` (default 8 -> 8x8 = 64 tokens)
            or rectangular ``(grid_h, grid_w)`` tuple (e.g. ``(8, 16)`` for panoramic frames).
        image_width: Optional input frame width (defaults to ``image_size``).
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 64,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        grid_size: Union[int, Tuple[int, int]] = 8,
        image_width: Optional[int] = None,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.image_height = int(image_size)
        self.image_width = int(image_width) if image_width is not None else int(image_size)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        if isinstance(grid_size, (tuple, list)):
            self.grid_h, self.grid_w = int(grid_size[0]), int(grid_size[1])
        else:
            self.grid_h = self.grid_w = int(grid_size)
        self.grid_size = self.grid_h
        self.grid_shape = (self.grid_h, self.grid_w)
        self.num_patches = self.grid_h * self.grid_w

        stem_mid = max(32, embed_dim // 2)
        # 2-layer stride-2 Conv2d stem with LayerNorm + GELU, pooled cleanly to (grid_h, grid_w)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_mid, kernel_size=4, stride=2, padding=1),
            ChannelLayerNorm2d(stem_mid),
            nn.GELU(),
            nn.Conv2d(stem_mid, embed_dim, kernel_size=4, stride=2, padding=1),
            ChannelLayerNorm2d(embed_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((self.grid_h, self.grid_w)),
        )

        # Learnable [CLS] token + 2D spatial positional embeddings (1 + grid_size^2)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, 1 + self.num_patches, embed_dim) * 0.02
        )

        # 2-Layer Pre-LN ViT Encoder
        self.blocks = nn.ModuleList(
            [
                ViTPreLNBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=2)
                for _ in range(num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=2.0 ** 0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        frames: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode a batch of RGB frames ``[B, 3, H, W]`` in ``[0, 1]``.

        Returns:
            ``(e_t, last_attn)`` where:
                - ``e_t``: ``[B, embed_dim]`` pooled visual embedding
                - ``last_attn``: ``[B, num_heads, 1 + G*G, 1 + G*G]`` attention
                  weights from the last ViT layer (or ``None`` if ``return_attn=False``).
        """
        if frames.ndim != 4:
            raise ValueError(f"Expected frames of shape [B, C, H, W], got {tuple(frames.shape)}")
        batch_size = frames.shape[0]

        # Conv stem: [B, 3, H, W] -> [B, embed_dim, G, G] -> [B, G*G, embed_dim]
        feat = self.conv_stem(frames)
        tokens = feat.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]

        cls = self.cls_token.expand(batch_size, -1, -1)  # [B, 1, embed_dim]
        x = torch.cat([cls, tokens], dim=1) + self.pos_embed  # [B, 1 + num_patches, embed_dim]

        last_attn: Optional[torch.Tensor] = None
        for idx, block in enumerate(self.blocks):
            want_attn = return_attn and (idx == len(self.blocks) - 1)
            x, attn_w = block(x, return_attn=want_attn)
            if want_attn:
                last_attn = attn_w

        x = self.final_ln(x)
        e_t = self.out_proj(x[:, 0, :])  # Pool via [CLS] token
        return e_t, last_attn
