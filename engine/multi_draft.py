"""Two-state teacher-distilled proposal head for BF16 MiniCPM5."""
import torch
from torch import nn
from torch.nn import functional as F


class MultiDraft(nn.Module):
    def __init__(self, width=640):
        super().__init__()
        self.context = nn.Linear(3072, width, bias=False)
        self.anchor = nn.Linear(1536, width, bias=False)
        self.ff = nn.Sequential(nn.RMSNorm(width,eps=1e-5), nn.Linear(width,width*2),
                                nn.SiLU(), nn.Linear(width*2,width))
        self.next = nn.Linear(width,width,bias=False)
        self.voice = nn.Sequential(nn.RMSNorm(width,eps=1e-5),nn.Linear(width,1536,bias=False))

    def step(self, context, embed, rows):
        x = context + self.anchor(embed)
        x = x + self.ff(x)
        return x, F.linear(self.voice(x),rows)
