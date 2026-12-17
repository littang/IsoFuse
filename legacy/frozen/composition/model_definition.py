import torch
from torch import nn
class Model(nn.Module):

    def __init__(self, kind, base, support):
        super().__init__()
        self.kind = kind
        self.register_buffer('base', base.clone())
        self.register_buffer('support', support.clone())
        if kind == 'global_MAE_convex':
            self.logits = nn.Parameter(torch.zeros(3))
        else:
            self.offset = nn.Parameter(torch.zeros((3, len(support))))

    def forward(self, x):
        if self.kind == 'global_MAE_convex':
            w = torch.softmax(self.logits, 0)[:, None]
        else:
            offset = self.offset * (self.support >= 2)[None, :] if self.kind == 'support_shrunk_type_MAE' else self.offset
            w = torch.softmax(self.base[:, None] + offset, 0)
        q = (x * w[None, :, :]).sum(1)
        q = q / q.sum(1, keepdim=True)
        return (q, w)

    def penalty(self):
        if self.kind == 'global_MAE_convex':
            return torch.tensor(0.0, device=self.base.device)
        if self.kind == 'support_shrunk_type_MAE':
            return 0.001 * (self.offset ** 2 / (self.support.clamp_min(1) / 4)[None, :]).mean()
        return 0.001 * (self.offset ** 2).mean()
