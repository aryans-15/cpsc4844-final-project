import numpy as np
import torch

from train.constants import EVAL_BATCH, RATE_FLOOR, SEQ_LEN
from train.hmm import forward_filter, next_obs_mixture_logpmf, next_pred, poisson_nll

def training_mean(train_counts, train_mask):
    targets = train_counts[:, 1:].astype(float)
    valid = train_mask[:, 1:]
    return (targets * valid[:, :, None]).sum((0, 1)) / valid.sum()

def constant_rates(mean, counts):
    rates = np.maximum(mean, RATE_FLOOR)
    return np.broadcast_to(rates, (len(counts), SEQ_LEN, counts.shape[2]))

def recent_history_rates(mean, counts, window, alpha):
    history = counts[:, :SEQ_LEN].astype(float)
    zero_bin = np.zeros_like(history[:, :1])
    cumulative = np.concatenate([zero_bin, np.cumsum(history, axis=1)], axis=1)
    bins = np.arange(SEQ_LEN)
    first_bin = np.maximum(0, bins - window + 1)
    window_sums = cumulative[:, bins + 1] - cumulative[:, first_bin]
    window_sizes = (bins + 1 - first_bin)[None, :, None]
    recent_mean = window_sums / window_sizes
    return np.maximum((1 - alpha) * mean + alpha * recent_mean, RATE_FLOOR)

def hmm_rates(hmm, counts, mask):
    counts = counts.astype(float)
    belief, _, _ = forward_filter(counts, hmm['pi'], hmm['A'], hmm['lam'], mask)
    next_state_probs, mean_rates = next_pred(belief[:, :-1], hmm['A'], hmm['lam'])
    valid = mask[:, 1:]
    log_pmf = next_obs_mixture_logpmf(counts[:, 1:], next_state_probs, hmm['lam'])
    mixture_loss = float(-(log_pmf * valid).sum() / valid.sum())
    return mean_rates, mixture_loss

def score_by_sequence(rates, counts, mask):
    valid = mask[:, 1:]
    per_bin_loss = poisson_nll(rates, counts[:, 1:].astype(float)).sum(-1)
    loss_per_sequence = (per_bin_loss * valid).sum(1)
    entries_per_sequence = valid.sum(1) * counts.shape[2]
    return loss_per_sequence, entries_per_sequence

def pooled(loss, n_entries):
    return float(loss.sum() / n_entries.sum())

def score(rates, counts, mask):
    return pooled(*score_by_sequence(rates, counts, mask))

def select_recent_history(mean, val_counts, val_mask, windows, alphas):
    grid = []
    for alpha in alphas:
        for window in windows:
            rates = recent_history_rates(mean, val_counts, window, alpha)
            grid.append(dict(window=window, alpha=alpha, val=score(rates, val_counts, val_mask)))
    best = min(grid, key=lambda row: (round(row['val'], 10), row['alpha'], row['window']))
    return dict(best, is_constant=best['alpha'] == 0, grid=grid)

@torch.no_grad()
def transformer_rates(model, counts, device, batch=EVAL_BATCH):
    model.eval()
    batches = []
    for start in range(0, len(counts), batch):
        inputs = torch.as_tensor(counts[start:start + batch, :SEQ_LEN]).to(device)
        batches.append(model(inputs).cpu().numpy().astype(float))
    return np.concatenate(batches)
