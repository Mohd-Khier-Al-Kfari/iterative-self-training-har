# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class _MixerBlock(nn.Module):
    """
    x: [B, S, C]  (S = num_tokens, C = embed_dim)
    token-MLP mixes across S, channel-MLP mixes across C.
    """
    def __init__(self, num_tokens: int, embed_dim: int, token_dim: int, channel_dim: int, dropout: float = 0.0):
        super().__init__()
        # IMPORTANT: token MLP in/out = num_tokens
        self.ln1 = nn.LayerNorm(embed_dim)
        self.token_mlp = _MLP(num_tokens, token_dim, num_tokens, dropout=dropout)

        # IMPORTANT: channel MLP in/out = embed_dim
        self.ln2 = nn.LayerNorm(embed_dim)
        self.channel_mlp = _MLP(embed_dim, channel_dim, embed_dim, dropout=dropout)

    def forward(self, x):                   # [B, S, C]
        # Token mixing (operate over S)
        y = self.ln1(x)                     # [B, S, C]
        y = y.transpose(1, 2)               # [B, C, S]
        y = self.token_mlp(y)               # last dim == S
        y = y.transpose(1, 2)               # [B, S, C]
        x = x + y

        # Channel mixing (operate over C)
        y = self.ln2(x)                     # [B, S, C]
        y = self.channel_mlp(y)             # last dim == C
        x = x + y
        return x


def create_mixer_core_model(
    input_shape: Tuple[int, int],
    model_name: str = "mixer_core",
    *,
    patch_size: Tuple[int, int] = (3, 25),   # must divide (num_channels, window_size)
    embed_dim: int = 256,
    token_dim: int = 128,
    channel_dim: int = 512,
    num_blocks: int = 6,
    dropout: float = 0.1,
    use_rgb_embedding: bool = True,
    rgb_kernel_t: int = 15
):
    """
    Input shape param: (window_size, num_channels)
    Forward expects [B, T, C] (or [T, C]).
    Output: [B, 1, embed_dim]
    """
    window_size, num_channels = input_shape
    pf, pt = patch_size
    if num_channels % pf != 0 or window_size % pt != 0:
        raise ValueError(
            f"patch_size must divide input (C={num_channels}, T={window_size}); got patch={patch_size}"
        )

    class MixerCoreModel(nn.Module):
        def __init__(self):
            super().__init__()
            in_ch = 3 if use_rgb_embedding else 1
            self.use_rgb = use_rgb_embedding

            if self.use_rgb:
                pad_t = rgb_kernel_t // 2
                self.har_to_rgb = nn.Conv2d(1, 3, kernel_size=(1, rgb_kernel_t), padding=(0, pad_t))

            self.patch_embed = nn.Conv2d(in_ch, embed_dim, kernel_size=(pf, pt), stride=(pf, pt))

            self.num_tokens = (num_channels // pf) * (window_size // pt)

            self.blocks = nn.Sequential(
                *[_MixerBlock(self.num_tokens, embed_dim, token_dim, channel_dim, dropout=dropout)
                  for _ in range(num_blocks)]
            )
            self.pre_head_ln = nn.LayerNorm(embed_dim)

            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        def forward(self, x):
            # Accept [T, C] or [B, T, C]
            if x.dim() == 2:
                x = x.unsqueeze(0)
            # [B, T, C] -> [B, C, T]
            x = x.permute(0, 2, 1)

            # [B, 1, C, T]
            x = x.unsqueeze(1)
            if self.use_rgb:
                x = self.har_to_rgb(x)  # [B, 3, C, T]

            # Patchify: [B, embed_dim, C/pf, T/pt]
            x = self.patch_embed(x)
            B, C, H, W = x.shape

            # Tokens: [B, S, C]
            x = x.reshape(B, C, H * W).transpose(1, 2)

            # Mixer blocks
            x = self.blocks(x)
            x = self.pre_head_ln(x)

            # Global mean over tokens → [B, C]
            x = x.mean(dim=1)

            # Match conv-core convention: [B, 1, embed_dim]
            x = x.unsqueeze(1)
            return x

    return MixerCoreModel()
