import torch
import torch.nn as nn
import torch.nn.functional as F

class IQAConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out), c_out),
        )
        self.skip = nn.Identity() if (c_in == c_out and stride == 1) else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
            nn.GroupNorm(min(8, c_out), c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))

class MultiHeadIQA(nn.Module):
    def __init__(self, d_args: dict):
        super().__init__()
        self.d_args = d_args
        self.in_ch = d_args.get('in_ch', 2)
        self.base = d_args.get('base', 32)
        self.n_heads = d_args.get('n_heads', 4)
        self.hidden = d_args.get('hidden', 256)
        self.dropout = d_args.get('dropout', 0.15)
        widths = d_args.get('widths', (2, 4, 6, 8))

        b = self.base
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_ch, b, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, b),
            nn.SiLU(inplace=True),
        )
        chans = [b] + [b * w for w in widths]
        self.stages = nn.Sequential(*[IQAConvBlock(chans[i], chans[i + 1], stride=2) for i in range(len(widths))])
        self.shared_fc = nn.Sequential(
            nn.Linear(chans[-1] * 2, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(self.dropout),
        )
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(self.hidden, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
            for _ in range(self.n_heads)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        feat = self.shared_fc(torch.cat([F.adaptive_avg_pool2d(h, 1).flatten(1),
                                         F.adaptive_max_pool2d(h, 1).flatten(1)], dim=1))

        return torch.sigmoid(torch.cat([head(feat) for head in self.heads], dim=-1))
