import hashlib
import urllib.request
from itertools import combinations

import h5py
import numpy as np

from train.constants import CHUNK_LEN, EVAL_STRIDE, MIN_LEN, TRAIN_STRIDE
from train.files import content_id, file_sha256, load_npz, log
from train.hmm import sample

SPLITS = ('train', 'val', 'test')
SPLIT_ABBREVIATIONS = (('tr', 'train'), ('va', 'val'), ('te', 'test'))
ID_KEYS = ('Xtr', 'Mtr', 'Xva', 'Mva', 'Xte', 'Mte')
COST_TOLERANCE = 1e-12

def allocate(type_counts, quotas):
    """Split each trial type across train/val/test so every split has its exact quota and the
    type proportions are as close to equal as possible (controlled rounding by dynamic programming)."""
    type_counts = np.asarray(type_counts, int)
    quotas = np.asarray(quotas, int)
    n_trials = type_counts.sum()
    if quotas.sum() != n_trials:
        raise ValueError(f'allocate: quotas {quotas.tolist()} do not sum to the number of trials {n_trials}')
    n_splits = len(quotas)

    product = np.outer(type_counts, quotas)
    ideal = product / n_trials
    rounded_down = (product // n_trials).astype(int)
    can_round_up = (product % n_trials) != 0
    missing_per_split = quotas - rounded_down.sum(0)
    missing_per_type = type_counts - rounded_down.sum(1)

    best_by_state = {tuple([0] * n_splits): (0.0, [])}
    for type_index in range(len(type_counts)):
        options = [splits_rounded_up
                   for splits_rounded_up in combinations(range(n_splits), int(missing_per_type[type_index]))
                   if all(can_round_up[type_index, split] for split in splits_rounded_up)]
        next_best = {}
        for state, (cost, path) in best_by_state.items():
            for splits_rounded_up in options:
                new_state = list(state)
                for split in splits_rounded_up:
                    new_state[split] += 1
                if any(new_state[split] > missing_per_split[split] for split in range(n_splits)):
                    continue
                new_cost = cost + sum(1 - 2 * (ideal[type_index, split] - rounded_down[type_index, split])
                                      for split in splits_rounded_up)
                key = tuple(new_state)
                if key not in next_best or new_cost < next_best[key][0] - COST_TOLERANCE:
                    next_best[key] = (new_cost, path + [splits_rounded_up])
        best_by_state = next_best

    final_state = tuple(int(x) for x in missing_per_split)
    if final_state not in best_by_state:
        raise RuntimeError('allocate: no feasible controlled rounding')
    table = rounded_down.copy()
    for type_index, splits_rounded_up in enumerate(best_by_state[final_state][1]):
        for split in splits_rounded_up:
            table[type_index, split] += 1
    return table

def split_trials(trial_type, quotas, seed):
    trial_type = np.asarray(trial_type)
    types, type_counts = np.unique(trial_type, return_counts=True)
    table = allocate(type_counts, [quotas[split] for split in SPLITS])
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(trial_type), '<U5')
    for row, trial_type_value in zip(table, types):
        indices = np.where(trial_type == trial_type_value)[0]
        rng.shuffle(indices)
        edges = np.cumsum(np.concatenate([[0], row]))
        for j, split in enumerate(SPLITS):
            assignment[indices[edges[j]:edges[j + 1]]] = split
    return assignment

def check_split(trial_id, split, quotas):
    trial_id = np.asarray(trial_id)
    ids = {name: set(trial_id[split == name].tolist()) for name in SPLITS}
    for name in SPLITS:
        assert len(ids[name]) == quotas[name], f'{name}: {len(ids[name])} trials, expected {quotas[name]}'
    no_overlap = not (ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test'])
    assert no_overlap, 'splits overlap'
    assert ids['train'] | ids['val'] | ids['test'] == set(trial_id.tolist()), 'trials missing from the split'

def manifest_text(trial_id, trial_type, split):
    lines = ['trial_id,trial_type,split']
    for identifier, kind, name in zip(trial_id, trial_type, split):
        lines.append(f'{identifier},{kind},{name}')
    return '\n'.join(lines) + '\n'

def freeze_manifest(path, trial_id, trial_type, split):
    text = manifest_text(trial_id, trial_type, split)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f'{path} exists and differs from the split computed now; the split is frozen')
    else:
        path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def covered(observed_intervals, start, stop):
    starts_before = observed_intervals[:, 0] <= start
    ends_after = observed_intervals[:, 1] >= stop
    return bool((starts_before & ends_after).any())

def read_nwb(path):
    if not path.exists():
        raise FileNotFoundError(f'NWB file not found: {path}\nGet it with: python run.py --stages download')
    with h5py.File(path, 'r') as file:
        trials, units = file['intervals/trials'], file['units']
        spike_times = units['spike_times'][:]
        spike_ends = units['spike_times_index'][:]
        interval_rows = units['obs_intervals'][:]
        interval_ends = units['obs_intervals_index'][:]
        return dict(start=trials['start_time'][:], stop=trials['stop_time'][:], trial_id=trials['id'][:],
                    trial_type=trials['trial_type'][:], unit_id=units['id'][:],
                    spikes=np.split(spike_times, spike_ends[:-1]),
                    obs=np.split(interval_rows, interval_ends[:-1]))

def fully_observed_units(session, start, stop, n_trials):
    observed = []
    for unit_intervals in session['obs']:
        covers_every_trial = all(covered(unit_intervals, start[t], stop[t]) for t in range(n_trials))
        observed.append(covers_every_trial)
    return np.array(observed)

def training_firing_rates(spikes, start, stop, train_trials):
    duration = float((stop[train_trials] - start[train_trials]).sum())
    rates = []
    for unit_spikes in spikes:
        n_spikes = sum(np.searchsorted(unit_spikes, stop[t]) - np.searchsorted(unit_spikes, start[t])
                       for t in train_trials)
        rates.append(n_spikes / duration)
    return np.array(rates), duration

def bin_trials(spikes, start, stop, kept_units, bin_ms):
    width = bin_ms / 1000.0
    trial_counts = []
    for t in range(len(start)):
        n_bins = int(np.floor((stop[t] - start[t]) / width))
        edges = start[t] + width * np.arange(n_bins + 1)
        per_unit = [np.histogram(spikes[unit], edges)[0] for unit in kept_units]
        trial_counts.append(np.stack(per_unit, 1).astype(np.int16))
    return trial_counts

def build_session(path, quotas, seed, bin_ms, min_rate_hz, max_trials=None):
    session = read_nwb(path)
    n_trials = len(session['start'])
    if max_trials is not None:
        n_trials = min(max_trials, n_trials)
    start, stop = session['start'][:n_trials], session['stop'][:n_trials]
    trial_id, trial_type = session['trial_id'][:n_trials], session['trial_type'][:n_trials]
    n_units = len(session['spikes'])

    observed = fully_observed_units(session, start, stop, n_trials)
    split = split_trials(trial_type, quotas, seed)
    check_split(trial_id, split, quotas)
    train_trials = np.where(split == 'train')[0]
    rate_hz, train_duration = training_firing_rates(session['spikes'], start, stop, train_trials)
    kept_units = np.where(observed & (rate_hz >= min_rate_hz))[0]

    trial_counts = bin_trials(session['spikes'], start, stop, kept_units, bin_ms)
    lengths = np.array([len(counts) for counts in trial_counts])
    types = np.unique(trial_type)
    audit = dict(n_trials=int(n_trials), n_units_total=int(n_units), n_units_fully_observed=int(observed.sum()),
                 n_units_kept=int(len(kept_units)), min_rate_hz=min_rate_hz, train_duration_s=train_duration,
                 bin_ms=bin_ms, split_seed=seed,
                 split_sizes={name: int((split == name).sum()) for name in SPLITS},
                 trials_per_type={str(kind): {name: int(((trial_type == kind) & (split == name)).sum())
                                              for name in SPLITS} for kind in types},
                 bins_per_trial=dict(min=int(lengths.min()), median=int(np.median(lengths)), max=int(lengths.max())),
                 bins_per_split={name: int(lengths[split == name].sum()) for name in SPLITS})
    arrays = dict(counts=np.concatenate(trial_counts), offsets=np.concatenate([[0], np.cumsum(lengths)]),
                  trial_id=trial_id, trial_type=trial_type, split=split, unit_row=kept_units,
                  unit_id=session['unit_id'][kept_units], rate_hz_train=rate_hz[kept_units])
    return arrays, audit

def session_trials(counts):
    offsets, all_counts = counts['offsets'], counts['counts']
    return [all_counts[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]

def make_chunks(trials, trial_ids, chunk_len=CHUNK_LEN, stride=EVAL_STRIDE, min_len=MIN_LEN):
    chunks, masks, chunk_trial, chunk_start = [], [], [], []
    n_neurons = trials[0].shape[1]
    for trial_id, trial in zip(trial_ids, trials):
        for start in range(0, len(trial) - min_len + 1, stride):
            segment = trial[start:start + chunk_len]
            if len(segment) < min_len:
                continue
            padded = np.zeros((chunk_len, n_neurons), np.int16)
            padded[:len(segment)] = segment
            valid = np.zeros(chunk_len, bool)
            valid[:len(segment)] = True
            chunks.append(padded)
            masks.append(valid)
            chunk_trial.append(trial_id)
            chunk_start.append(start)
    return np.stack(chunks), np.stack(masks), np.array(chunk_trial), np.array(chunk_start)

def split_bins(counts, split):
    trials = session_trials(counts)
    chosen = [trials[i].astype(float) for i in np.where(counts['split'] == split)[0]]
    return np.concatenate(chosen), [len(trial) for trial in chosen]

def make_fixture(path, n_trials=60, n_units=16, seed=0):
    rng = np.random.default_rng(seed)
    bin_width, n_states = 0.02, 3
    rates = rng.uniform(0.02, 0.4, (n_states, n_units))
    rates[:, -1] = 0.002
    stay_probability = 1 - 0.03 * n_states
    transitions = np.full((n_states, n_states), 0.03) + np.eye(n_states) * stay_probability
    start, stop = [], []
    spikes = [[] for _ in range(n_units)]
    now = 0.0
    for _ in range(n_trials):
        n_bins = int(rng.integers(80, 150))
        state = int(rng.integers(n_states))
        for b in range(n_bins):
            if b:
                state = int(rng.choice(n_states, p=transitions[state]))
            bin_counts = rng.poisson(rates[state])
            for unit in range(n_units):
                spikes[unit].extend(now + bin_width * (b + rng.random(bin_counts[unit])))
        start.append(now)
        stop.append(now + n_bins * bin_width + 1e-6)
        now += n_bins * bin_width + 0.5
    spike_times = [np.sort(np.array(s, float)) for s in spikes]
    observed = [np.array([[-1.0, now + 1.0]]) for _ in range(n_units)]
    observed[0] = np.array([[-1.0, start[5] + 0.1], [stop[5] + 0.1, now + 1.0]])

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as file:
        units = file.create_group('units')
        units['id'] = np.arange(n_units)
        units['spike_times'] = np.concatenate(spike_times)
        units['spike_times_index'] = np.cumsum([len(s) for s in spike_times])
        units['obs_intervals'] = np.concatenate(observed)
        units['obs_intervals_index'] = np.cumsum([len(o) for o in observed])
        trials = file.create_group('intervals/trials')
        trials['start_time'] = np.array(start)
        trials['stop_time'] = np.array(stop)
        trials['id'] = np.arange(n_trials)
        trials['trial_type'] = np.arange(n_trials) % 4

def n_targets(mask):
    return int(mask[:, 1:].sum())

def make_real(counts):
    out = {}
    trials = session_trials(counts)
    for abbreviation, split in SPLIT_ABBREVIATIONS:
        stride = TRAIN_STRIDE if split == 'train' else EVAL_STRIDE
        trial_indices = np.where(counts['split'] == split)[0]
        chunks, masks, chunk_trial, chunk_start = make_chunks(
            [trials[i] for i in trial_indices], trial_indices, stride=stride)
        out[f'X{abbreviation}'] = chunks
        out[f'M{abbreviation}'] = masks
        out[f'trial{abbreviation}'] = chunk_trial
        out[f'start{abbreviation}'] = chunk_start
    out['data_id'] = np.array(content_id(out, ID_KEYS))
    return out

def make_synthetic(hmm, sizes, seeds):
    out = {}
    for abbreviation, split in SPLIT_ABBREVIATIONS:
        rng = np.random.default_rng(seeds[split])
        counts, states = sample(hmm['pi'], hmm['A'], hmm['lam'], sizes[split], CHUNK_LEN, rng)
        out[f'X{abbreviation}'] = counts.astype(np.int16)
        out[f'M{abbreviation}'] = np.ones((sizes[split], CHUNK_LEN), bool)
        out[f'z{abbreviation}'] = states.astype(np.int8)
    out.update(pi=hmm['pi'], A=hmm['A'], lam=hmm['lam'])
    out['data_id'] = np.array(content_id(out, ID_KEYS))
    return out

def download(data_cfg, destination):
    url = f"https://api.dandiarchive.org/api/assets/{data_cfg['dandi_asset_id']}/download/"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix('.part')
        log(f'downloading {url} -> {destination}')
        urllib.request.urlretrieve(url, partial)
        partial.rename(destination)
    digest = file_sha256(destination)
    if digest != data_cfg['sha256']:
        raise RuntimeError(f'{destination}: SHA-256 {digest} does not match the expected {data_cfg["sha256"]}')
    log(f'{destination} verified (DANDI {data_cfg["dandiset"]}, version {data_cfg["version"]})')

def dataset(cfg, setting):
    return load_npz(cfg.path('prepared', f'{setting}.npz'))

def counts(cfg):
    return load_npz(cfg.path('prepared', 'counts.npz'))
