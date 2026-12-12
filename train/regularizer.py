import numpy as np
import torch

from train.constants import SD_FLOOR, SEQ_LEN, WINDOW

DISTANCE_FLOOR = 1e-8
LOG_FLOOR = 1e-12

def window_positions(mask, window=WINDOW, seq_len=SEQ_LEN):
    last_bins = range(window - 1, seq_len)
    window_is_valid = np.stack([mask[:, t - window + 1:t + 1].all(1) for t in last_bins], 1)
    chunk_index, offset = np.where(window_is_valid)
    return chunk_index, offset + window - 1

def extract_windows(counts, chunk_index, last_bin, window=WINDOW):
    return np.stack([counts[chunk, t - window + 1:t + 1] for chunk, t in zip(chunk_index, last_bin)])

def sample_windows(counts, mask, n_windows, seed, window=WINDOW):
    rng = np.random.default_rng(seed)
    chunk_index, last_bin = window_positions(mask, window)
    chosen = rng.permutation(len(chunk_index))[:n_windows]
    chunk_index, last_bin = chunk_index[chosen], last_bin[chosen]
    windows = extract_windows(counts, chunk_index, last_bin, window)
    return windows, chunk_index, last_bin

def train_log1p_stats(train_counts, train_mask):
    features = np.log1p(train_counts[train_mask].astype(float))
    return features.mean(0), np.maximum(features.std(0), SD_FLOOR)

def window_descriptor(windows, mu, sd):
    standardized = (np.log1p(windows.astype(float)) - mu) / sd
    return standardized.reshape(len(windows), -1)

def phate_operator(points, params, diffusion_time, n_jobs=4):
    import phate
    operator = phate.PHATE(n_components=2, knn=params['knn'], decay=params['decay'], gamma=params['gamma'],
                           t=diffusion_time, knn_dist='euclidean', random_state=0, verbose=0, n_jobs=n_jobs)
    return operator.fit(points)

def make_anchors(train_counts, train_mask, params, n_jobs=4):
    from scipy.spatial.distance import pdist, squareform
    from sklearn.decomposition import PCA

    windows, chunk_index, last_bin = sample_windows(train_counts, train_mask, params['anchors'], params['seed'])
    n_anchors = len(windows)
    mu, sd = train_log1p_stats(train_counts, train_mask)
    n_pca = min(params['n_pca'], n_anchors - 1, windows.shape[1] * windows.shape[2])
    descriptors = window_descriptor(windows, mu, sd)
    reduced = PCA(n_pca, random_state=0).fit_transform(descriptors)

    operator = phate_operator(reduced, params, 'auto', n_jobs)
    potential = np.asarray(operator.diff_potential)
    target_dist = squareform(pdist(potential)).astype(np.float32)
    upper_triangle = np.triu_indices(n_anchors, 1)
    return dict(chunk=chunk_index, pos=last_bin, windows=windows, target_dist=target_dist,
                target_mean=np.float32(target_dist[upper_triangle].mean()),
                optimal_t=np.int32(operator.optimal_t), potential=potential.astype(np.float32),
                n_pca=np.int32(n_pca))

def distance_matching_penalty(activations, target_dist_normalized, pair_index=None):
    if pair_index is None:
        pair_index = torch.triu_indices(len(activations), len(activations), 1, device=activations.device)
    rows, cols = pair_index[0], pair_index[1]
    distances = torch.cdist(activations, activations)[rows, cols]
    distances = distances / distances.mean().clamp_min(DISTANCE_FLOOR)
    target = target_dist_normalized[rows, cols]
    return ((distances - target) ** 2).mean()

def effective_rank(activations):
    if isinstance(activations, torch.Tensor):
        singular_values = torch.linalg.svdvals(activations - activations.mean(0))
        share = singular_values ** 2 / (singular_values ** 2).sum()
        return float(torch.exp(-(share * torch.log(share + LOG_FLOOR)).sum()))
    activations = np.asarray(activations)
    singular_values = np.linalg.svd(activations - activations.mean(0), compute_uv=False)
    share = singular_values ** 2 / (singular_values ** 2).sum()
    return float(np.exp(-(share * np.log(share + LOG_FLOOR)).sum()))

@torch.no_grad()
def window_reps(model, windows, device):
    _, activations = model(torch.as_tensor(windows).to(device), True)
    last_layer = activations[-1]
    return last_layer[:, -1].cpu().numpy()
