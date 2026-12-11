"""Small CPU-compatible minute-sequence baselines; all inputs end at prediction time."""
from __future__ import annotations

import math
import torch
from torch import nn


class CausalConv(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.norm = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(.15)

    def forward(self, x):
        return x + self.dropout(torch.relu(self.norm(self.conv(nn.functional.pad(x, (self.pad, 0))))))


class MinuteSequenceNet(nn.Module):
    def __init__(self, kind: str, input_features: int = 8, hidden: int = 32):
        super().__init__()
        self.kind = kind
        self.proj = nn.Linear(input_features + 1, hidden)
        if kind == "cnn":
            self.body = nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=1),nn.ReLU(),
                                      nn.Conv1d(hidden,hidden,5,padding=2),nn.ReLU(),nn.Dropout(.15))
        elif kind == "tcn":
            self.body = nn.Sequential(CausalConv(hidden,1),CausalConv(hidden,2),
                                      CausalConv(hidden,4),CausalConv(hidden,8))
        elif kind in ("gru","lstm"):
            self.body = (nn.GRU if kind == "gru" else nn.LSTM)(hidden,hidden,batch_first=True)
        elif kind == "transformer":
            layer=nn.TransformerEncoderLayer(hidden,4,dim_feedforward=64,dropout=.15,batch_first=True)
            self.body=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        else: raise ValueError(kind)
        self.head=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,1))

    def forward(self, values, mask):
        # Zero-filled absent bars always have an explicit mask channel.
        x=self.proj(torch.cat((values*mask.unsqueeze(-1),mask.unsqueeze(-1)),dim=-1))
        if self.kind in ("cnn","tcn"):
            h=self.body(x.transpose(1,2)).transpose(1,2)
        elif self.kind in ("gru","lstm"):
            h,_=self.body(x)
        else:
            length=x.shape[1]
            pos=torch.arange(length,device=x.device).float().unsqueeze(1)
            frequency=torch.exp(torch.arange(0,x.shape[2],2,device=x.device).float()*(-math.log(10000)/x.shape[2]))
            x=x.clone();x[:,:,0::2]+=torch.sin(pos*frequency);x[:,:,1::2]+=torch.cos(pos*frequency)
            # Key masking disallows attention to fabricated absent minutes.
            h=self.body(x,src_key_padding_mask=~mask.bool())
        return self.head(h[:,-1,:]).squeeze(-1)
