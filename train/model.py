import torch
import torch.nn as nn
import torch.nn.functional as F

from train.constants import RATE_FLOOR

class Block(nn.Module):
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.norm_attention = nn.LayerNorm(d)
        self.norm_feedforward = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.feedforward = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.dropout = nn.Dropout(p)

    def forward(self, x, causal_mask):
        normed = self.norm_attention(x)
        attended, _ = self.attention(normed, normed, normed, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(attended)
        return x + self.dropout(self.feedforward(self.norm_feedforward(x)))

class CausalCountTransformer(nn.Module):
    def __init__(self, n_neurons, d=128, heads=4, ff=512, layers=2, p=0.1, max_len=64):
        super().__init__()
        self.cfg = dict(n_neurons=n_neurons, d=d, heads=heads, ff=ff, layers=layers, p=p, max_len=max_len)
        self.input_projection = nn.Linear(n_neurons, d)
        self.position_embedding = nn.Embedding(max_len, d)
        self.dropout = nn.Dropout(p)
        self.blocks = nn.ModuleList([Block(d, heads, ff, p) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d)
        self.output_head = nn.Linear(d, n_neurons)
        self.register_buffer('mu', torch.zeros(n_neurons))
        self.register_buffer('sd', torch.ones(n_neurons))

    def set_norm(self, mu, sd):
        self.mu.copy_(torch.as_tensor(mu))
        self.sd.copy_(torch.as_tensor(sd))

    def features(self, counts):
        return (torch.log1p(counts.float()) - self.mu) / self.sd

    def forward(self, counts, return_acts=False):
        n_bins = counts.shape[1]
        device = counts.device
        causal_mask = torch.triu(torch.ones(n_bins, n_bins, dtype=torch.bool, device=device), 1)
        positions = self.position_embedding(torch.arange(n_bins, device=device))
        hidden = self.dropout(self.input_projection(self.features(counts)) + positions)
        activations = [hidden]
        for block in self.blocks:
            hidden = block(hidden, causal_mask)
            activations.append(hidden)
        rate = F.softplus(self.output_head(self.final_norm(hidden))) + RATE_FLOOR
        if return_acts:
            return rate, activations
        return rate

def shift(counts, mask):
    return counts[:, :-1], counts[:, 1:], mask[:, 1:]

def poisson_loss(rate, target, valid):
    per_entry = rate - target.float() * torch.log(rate)
    weight = valid[..., None].float()
    return (per_entry * weight).sum() / (weight.sum() * rate.shape[-1])

def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def save_checkpoint(model, update, path, **extra):
    torch.save(dict(sd=model.state_dict(), cfg=model.cfg, update=update, **extra), path)

def load_checkpoint(path, device=None):
    device = device or default_device()
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or not {'sd', 'cfg'} <= set(checkpoint):
        raise ValueError(f'load_checkpoint: {path} is not a checkpoint dict with keys sd, cfg')
    model = CausalCountTransformer(**checkpoint['cfg']).to(device)
    model.load_state_dict(checkpoint['sd'], strict=True)
    model.eval()
    return model, checkpoint
