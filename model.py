"""Time-conditioned residual U-Net for epsilon prediction (no diffusion libraries)."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def norm(channels):
    return nn.GroupNorm(math.gcd(channels, 32), channels)


class TimeEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mlp = nn.Sequential(nn.Linear(channels, channels * 4), nn.SiLU(),
                                 nn.Linear(channels * 4, channels * 4))

    def forward(self, t):
        half = self.channels // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        phase = t.float()[:, None] * freq[None]
        return self.mlp(torch.cat([phase.sin(), phase.cos()], dim=-1))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, time_dim, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Sequential(norm(cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1))
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, cout))
        self.conv2 = nn.Sequential(norm(cout), nn.SiLU(), nn.Dropout(dropout),
                                   nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(x) + self.time(t)[:, :, None, None]
        return self.skip(x) + self.conv2(h)


class Attention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm = norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h*w).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2),
                                           v.transpose(-1, -2))
        return x + self.proj(y.transpose(-1, -2).reshape(b, c, h, w))


class UNet(nn.Module):
    def __init__(self, base=64, dropout=0.1):
        super().__init__()
        if base < 8 or base % 4:
            raise ValueError('base must be >= 8 and divisible by 4')
        td = base * 4
        self.time = TimeEmbedding(base)
        self.input = nn.Conv2d(3, base, 3, padding=1)
        channels = [base, base * 2, base * 4, base * 4]
        self.downs, self.downsample = nn.ModuleList(), nn.ModuleList()
        prev = base
        for i, c in enumerate(channels):
            self.downs.append(nn.ModuleList([ResBlock(prev, c, td, dropout), ResBlock(c, c, td, dropout)]))
            if i < 3:
                self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
            prev = c
        self.mid1 = ResBlock(prev, prev, td, dropout)
        self.attn = Attention(prev)
        self.mid2 = ResBlock(prev, prev, td, dropout)
        self.ups = nn.ModuleList()
        for c in reversed(channels):
            self.ups.append(nn.ModuleList([ResBlock(prev + c, c, td, dropout), ResBlock(c, c, td, dropout)]))
            prev = c
        self.output = nn.Sequential(norm(base), nn.SiLU(), nn.Conv2d(base, 3, 3, padding=1))

    def forward(self, x, timesteps):
        t = self.time(timesteps)
        h, skips = self.input(x), []
        for i, (b1, b2) in enumerate(self.downs):
            h = b2(b1(h, t), t)
            skips.append(h)
            if i < len(self.downsample):
                h = self.downsample[i](h)
        h = self.mid2(self.attn(self.mid1(h, t)), t)
        for b1, b2 in self.ups:
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode='nearest')
            h = b2(b1(torch.cat([h, skip], dim=1), t), t)
        return self.output(h)
