import time
import warnings

import numpy as np
from scipy.special import gammaln, logsumexp

from train.constants import (
    EPS, HMM_INIT_RATE_FLOOR, HMM_KMEANS_SUBSAMPLE, HMM_TOL, RATE_FLOOR, RAW_PROB_FLOOR, RAW_RATE_FLOOR)

LOG_FLOOR = 1e-300

def sanitize(initial, transitions, rates):
    rates = np.maximum(np.asarray(rates, float), RATE_FLOOR)
    transitions = np.maximum(np.asarray(transitions, float), EPS)
    transitions /= transitions.sum(1, keepdims=True)
    initial = np.maximum(np.asarray(initial, float), EPS)
    initial /= initial.sum()
    return initial, transitions, rates

def stationary(transitions):
    eigenvalues, eigenvectors = np.linalg.eig(transitions.T)
    order = np.argsort(-eigenvalues.real)
    has_unique_stationary_state = len(eigenvalues) == 1 or abs(eigenvalues[order[1]]) <= 1 - 1e-9
    if not has_unique_stationary_state:
        return None
    distribution = np.abs(eigenvectors[:, order[0]].real)
    distribution /= distribution.sum()
    is_stationary = np.allclose(distribution @ transitions, distribution, atol=1e-8)
    if not is_stationary or (distribution < 0).any():
        return None
    return distribution

def log_emission(counts, rates):
    counts = np.asarray(counts, float)
    count_term = counts @ np.log(rates).T
    rate_term = rates.sum(1)
    factorial_term = gammaln(counts + 1).sum(-1, keepdims=True)
    return count_term - rate_term - factorial_term

def forward_filter(counts, initial, transitions, rates, mask=None):
    initial, transitions, rates = sanitize(initial, transitions, rates)
    counts = np.asarray(counts)
    n_sequences, n_bins, _ = counts.shape
    n_states = len(initial)
    log_emissions = log_emission(counts, rates)
    log_transitions = np.log(transitions)

    belief = np.zeros((n_sequences, n_bins, n_states))
    prior = np.zeros((n_sequences, n_bins, n_states))
    log_likelihood = np.zeros((n_sequences, n_bins))
    log_prior = np.tile(np.log(initial), (n_sequences, 1))

    for t in range(n_bins):
        prior[:, t] = np.exp(log_prior)
        log_joint = log_prior + log_emissions[:, t]
        log_likelihood[:, t] = logsumexp(log_joint, axis=1)
        log_belief = log_joint - log_likelihood[:, t:t + 1]
        belief[:, t] = np.exp(log_belief)
        log_prior = logsumexp(log_belief[:, :, None] + log_transitions[None], axis=1)

    if mask is not None:
        log_likelihood = np.where(mask, log_likelihood, 0.0)
    return belief, prior, log_likelihood

def next_pred(belief, transitions, rates):
    _, transitions, rates = sanitize(np.ones(transitions.shape[0]), transitions, rates)
    next_state_probs = belief @ transitions
    return next_state_probs, next_state_probs @ rates

def next_obs_mixture_logpmf(next_counts, next_state_probs, rates):
    rates = np.maximum(rates, RATE_FLOOR)
    log_weights = np.log(np.maximum(next_state_probs, LOG_FLOOR))
    return logsumexp(log_weights + log_emission(next_counts, rates), axis=-1)

def poisson_nll(rate, counts, eps=EPS):
    rate = np.maximum(rate, eps)
    return rate - counts * np.log(rate)

def sample(initial, transitions, rates, n_sequences, n_bins, rng):
    initial, transitions, rates = sanitize(initial, transitions, rates)
    n_states, n_neurons = rates.shape
    states = np.zeros((n_sequences, n_bins), int)
    counts = np.zeros((n_sequences, n_bins, n_neurons), np.int32)
    states[:, 0] = rng.choice(n_states, size=n_sequences, p=initial)
    cumulative_transitions = np.cumsum(transitions, 1)
    for t in range(n_bins):
        if t > 0:
            draws = rng.random(n_sequences)
            past_cumulative = cumulative_transitions[states[:, t - 1]]
            states[:, t] = np.minimum((draws[:, None] > past_cumulative).sum(1), n_states - 1)
        counts[:, t] = rng.poisson(rates[states[:, t]])
    return counts, states

def load_hmm(path):
    archive = np.load(path)
    missing = [key for key in ('pi', 'A', 'lam') if key not in archive.files]
    if missing:
        raise KeyError(f'load_hmm: {path} lacks keys {missing}')
    return {key: archive[key] for key in archive.files}

def hmm_seed(K, restart):
    return 1000 * K + restart

def _poisson_hmm(**kwargs):
    from hmmlearn.hmm import PoissonHMM
    return PoissonHMM(implementation='log', **kwargs)

def evaluation_params(start_probs, transitions, rates):
    initial, transitions, rates = sanitize(start_probs, transitions, rates)
    stationary_distribution = stationary(transitions)
    start = initial if stationary_distribution is None else stationary_distribution
    return start, initial, transitions, rates

def validation_score(start, transitions, rates, val_counts, val_mask):
    belief, _, log_likelihood = forward_filter(val_counts, start, transitions, rates, val_mask)
    n_valid = val_mask.sum()
    most_likely_state = belief.argmax(-1)[val_mask]
    occupancy = np.bincount(most_likely_state, minlength=len(start)) / n_valid
    return float(log_likelihood.sum() / n_valid), occupancy

def _em(model, counts, lengths):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(counts, lengths)
    return [float(value) for value in model.monitor_.history]

def _raw_params(model):
    return (np.maximum(model.startprob_, RAW_PROB_FLOOR),
            np.maximum(model.transmat_, RAW_PROB_FLOOR),
            np.maximum(model.lambdas_, RAW_RATE_FLOOR))

def fit_to_convergence(counts, lengths, val_counts, val_mask, K, restart, hmm_cfg, log=print):
    from sklearn.cluster import KMeans

    n_bins = len(counts)
    seed = hmm_seed(K, restart)
    started_at = time.time()

    kmeans = KMeans(K, n_init=1, random_state=seed).fit(counts[::HMM_KMEANS_SUBSAMPLE])
    model = _poisson_hmm(n_components=K, n_iter=hmm_cfg['init_iters'], tol=HMM_TOL, init_params='st',
                         params='stl', random_state=seed)
    model.lambdas_ = np.maximum(kmeans.cluster_centers_, HMM_INIT_RATE_FLOOR)
    trajectory = _em(model, counts, lengths)

    raw_params = _raw_params(model)
    start, _, transitions, rates = evaluation_params(*raw_params)
    val_ll, _ = validation_score(start, transitions, rates, val_counts, val_mask)
    blocks = [(len(trajectory), val_ll, np.nan)]
    slow_blocks = 0
    stopped = slow_blocks >= hmm_cfg['patience']

    while not stopped and len(trajectory) < hmm_cfg['max_iters']:
        model = _poisson_hmm(n_components=K, n_iter=hmm_cfg['block'], tol=0.0, init_params='', params='stl')
        model.startprob_, model.transmat_, model.lambdas_ = raw_params
        block_history = _em(model, counts, lengths)
        gain_per_bin = (block_history[-1] - trajectory[-1]) / (len(block_history) * n_bins)
        trajectory += block_history

        raw_params = _raw_params(model)
        start, _, transitions, rates = evaluation_params(*raw_params)
        val_ll, _ = validation_score(start, transitions, rates, val_counts, val_mask)
        blocks.append((len(trajectory), val_ll, gain_per_bin))

        slow_blocks = slow_blocks + 1 if gain_per_bin < hmm_cfg['tol'] else 0
        stopped = slow_blocks >= hmm_cfg['patience']
        log(f'K={K} r={restart} iter={len(trajectory)} val={val_ll:.5f} gain={gain_per_bin:.2e}')

    start, initial, transitions, rates = evaluation_params(*raw_params)
    val_ll, occupancy = validation_score(start, transitions, rates, val_counts, val_mask)
    train_ll = np.array(trajectory) / n_bins

    if stopped:
        stop_reason = (f"gain < {hmm_cfg['tol']} nats/bin/iteration in {hmm_cfg['patience']} "
                       f"consecutive blocks of {hmm_cfg['block']}")
    else:
        stop_reason = f"iteration cap {hmm_cfg['max_iters']}"
    block_records = [dict(iteration=int(iteration), val_ll_per_bin=float(val),
                          gain=None if np.isnan(gain) else float(gain))
                     for iteration, val, gain in blocks]
    record = dict(K=K, restart=restart, seed=seed, iterations=len(trajectory), converged=bool(stopped),
                  stop_reason=stop_reason, val_ll_per_bin=val_ll, train_ll_per_bin=float(train_ll[-1]),
                  min_state_occupancy=float(occupancy.min()), n_empty_states=int((occupancy < 1e-3).sum()),
                  n_likelihood_decreases=int((np.diff(train_ll) < -1e-10).sum()),
                  seconds_this_call=time.time() - started_at, blocks=block_records,
                  train_ll_trajectory=train_ll.tolist())
    params = dict(pi=start, startprob=initial, A=transitions, lam=rates)
    return params, record

def select(records):
    usable = [r for r in records
              if r['converged'] and r['n_empty_states'] == 0 and np.isfinite(r['val_ll_per_bin'])]
    if not usable:
        raise RuntimeError('select: no converged fit without empty states')
    best = max(usable, key=lambda r: r['val_ll_per_bin'])
    unconverged_but_better = [r for r in records
                              if not r['converged'] and r['val_ll_per_bin'] > best['val_ll_per_bin']]
    if unconverged_but_better:
        raise RuntimeError('select: an unconverged fit beats every converged fit on validation; raise hmm.max_iters')
    return best
