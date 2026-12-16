import torch
import torch.nn as nn

def _block(ci: int, co: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, stride=stride, padding=1),
        nn.GroupNorm(min(8, co), co),
        nn.SiLU(),
    )

class PolicyNet(nn.Module):
    def __init__(self, in_ch: int, n_actions: int, max_steps: int, base: int=32, depth: int=5,
                 hist_dim: int=16, hidden: int=256):
        super().__init__()
        layers, c = [], in_ch
        for i in range(depth):
            co = base * 2 ** min(i, 3)
            layers += [_block(c, co, 2), _block(co, co, 1)]
            c = co
        self.enc = nn.Sequential(*layers)
        self.hist = nn.Embedding(n_actions + 1, hist_dim)
        self.mlp = nn.Sequential(nn.Linear(2 * c + max_steps * hist_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
        nn.init.normal_(self.pi.weight, std=0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, image: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(image)
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3)), self.hist(history).flatten(1)], dim=1)
        z = self.mlp(f)

        return self.pi(z), self.v(z).squeeze(-1)
