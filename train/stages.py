import shutil

import numpy as np

from train.constants import BIN_MS, SEQ_LEN, SETTINGS
from train.data import (
    build_session, counts, dataset, download, freeze_manifest, make_fixture, make_real, make_synthetic, n_targets,
    split_bins)
from train.files import load_npz, log, read_json, write_json
from train.hmm import fit_to_convergence, load_hmm, select
from train.model import load_checkpoint
from train.predict import constant_rates, score, training_mean
from train.regularizer import make_anchors
from train.training import train

MIN_GAP = 1e-9

def selected_hmm(cfg):
    return load_hmm(cfg.path('hmm', 'selected.npz'))

def selection(cfg):
    return read_json(cfg.path('selection', 'training.json'))

def run_dir(cfg, setting, seed):
    return cfg.path('runs', setting, f's{seed}', 'log.json').parent

def reg_dir(cfg, weight, seed):
    if weight == 0:
        return run_dir(cfg, 'real', seed)
    return cfg.path('runs', 'regularized', f'lam{weight}_s{seed}', 'log.json').parent

def pilot_dir(cfg, setting, lr, multiple):
    return cfg.path('runs', 'pilot', f'{setting}_lr{lr:g}_x{multiple}', 'log.json').parent

def load_model(directory, device):
    return load_checkpoint(directory / 'best.pt', device)

def groups(setting, data, trial_info):
    if setting == 'real':
        return trial_info['trial_id'][data['trialte']]
    return np.arange(len(data['Xte']))

def anchors_(cfg):
    return load_npz(cfg.path('prepared', 'anchors.npz'))

def stage_download(cfg):
    if cfg.nwb:
        download(cfg['data'], cfg.nwb)

def stage_data(cfg):
    data_cfg = cfg['data']
    source = cfg.nwb
    if not source:
        source = cfg.path('fixture.nwb')
        make_fixture(source)
    arrays, audit = build_session(source, data_cfg['split'], data_cfg['split_seed'], BIN_MS,
                                  data_cfg['min_rate_hz'], data_cfg.get('max_trials'))
    freeze_manifest(cfg.path('split_manifest.csv'), arrays['trial_id'], arrays['trial_type'], arrays['split'])
    np.savez_compressed(cfg.path('prepared', 'counts.npz'), **arrays)
    np.savez_compressed(cfg.path('prepared', 'real.npz'), **make_real(arrays))
    log(f"split {audit['split_sizes']}, units {audit['n_units_kept']}/{audit['n_units_total']}")

def stage_hmm(cfg):
    train_counts, lengths = split_bins(counts(cfg), 'train')
    real = dataset(cfg, 'real')
    hmm_cfg = cfg['hmm']
    records = []
    for K in hmm_cfg['K']:
        for restart in range(hmm_cfg['restarts']):
            params, record = fit_to_convergence(train_counts, lengths, real['Xva'].astype(float), real['Mva'],
                                                K, restart, hmm_cfg, log)
            np.savez(cfg.path('hmm', f'fit_K{K}_r{restart}.npz'), **params)
            write_json(record, cfg.path('hmm', f'fit_K{K}_r{restart}.json'))
            records.append(record)

    best = select(records)
    shutil.copy(cfg.path('hmm', f"fit_K{best['K']}_r{best['restart']}.npz"), cfg.path('hmm', 'selected.npz'))
    long_fields = ('blocks', 'train_ll_trajectory')
    fits = [{key: value for key, value in record.items() if key not in long_fields} for record in records]
    summary = dict(K=best['K'], restart=best['restart'], val_ll_per_bin=best['val_ll_per_bin'],
                   iterations=best['iterations'], fits=fits)
    write_json(summary, cfg.path('hmm', 'selected.json'))
    log(f"selected K={best['K']} restart={best['restart']} val={best['val_ll_per_bin']:.4f}")

def stage_synthetic(cfg):
    real = dataset(cfg, 'real')
    synthetic_cfg = cfg['synthetic']
    sizes = dict(train=int(round(n_targets(real['Mtr']) / SEQ_LEN)),
                 val=int(round(n_targets(real['Mva']) / SEQ_LEN)),
                 test=synthetic_cfg['test_sequences'])
    synthetic = make_synthetic(selected_hmm(cfg), sizes, synthetic_cfg['seeds'])
    np.savez_compressed(cfg.path('prepared', 'synthetic.npz'), **synthetic)

def budget(cfg):
    train_cfg = cfg['train']
    steps_per_epoch = max(1, len(dataset(cfg, 'real')['Xtr']) // train_cfg['batch'])
    return dict(steps_per_epoch=steps_per_epoch,
                eval_every=max(1, steps_per_epoch // train_cfg['evals_per_epoch']),
                base_updates=steps_per_epoch * train_cfg['base_epochs'])

def run_training(cfg, setting, out_dir, seed, lr, updates, data=None, weight=0.0, anchors=None):
    schedule = budget(cfg)
    regularizer_cfg = cfg['regularizer']
    return train(data or dataset(cfg, setting), out_dir, seed, lr, updates, schedule['eval_every'],
                 schedule['steps_per_epoch'], cfg['model'], cfg['train'], dict(setting=setting), anchors=anchors,
                 weight=weight, anchor_batch=regularizer_cfg['anchor_batch'],
                 warmup_epochs=regularizer_cfg['warmup_epochs'])

def validation_gain(cfg, record, cutoff_update, setting):
    data = dataset(cfg, setting)
    constant_val = score(constant_rates(training_mean(data['Xtr'], data['Mtr']), data['Xva']),
                         data['Xva'], data['Mva'])
    best_before_cutoff = min(row['val'] for row in record['history'] if row['update'] <= cutoff_update)
    best_overall = record['best_val']
    improvement = (best_before_cutoff - best_overall) / max(constant_val - best_overall, MIN_GAP)
    return dict(best_val_first_part=best_before_cutoff, best_val_full=best_overall,
                best_update=record['best_update'], constant_val=constant_val,
                relative_improvement=float(improvement))

def stage_train(cfg):
    train_cfg = cfg['train']
    schedule = budget(cfg)
    base_multiple = train_cfg['budget_multiple']

    for lr in train_cfg['lr_grid']:
        for setting in SETTINGS:
            run_training(cfg, setting, pilot_dir(cfg, setting, lr, base_multiple), train_cfg['pilot_seed'], lr,
                         schedule['base_updates'] * base_multiple)
    pilot_logs = {}
    for lr in train_cfg['lr_grid']:
        for setting in SETTINGS:
            pilot_logs[(setting, lr)] = read_json(pilot_dir(cfg, setting, lr, base_multiple) / 'log.json')
    lr = min(train_cfg['lr_grid'], key=lambda candidate: pilot_logs[('real', candidate)]['best_val'])

    base_budget = schedule['base_updates']
    check = {setting: validation_gain(cfg, pilot_logs[(setting, lr)], base_budget, setting) for setting in SETTINGS}
    multiple, extension = base_multiple, None
    if any(entry['relative_improvement'] > train_cfg['extension_threshold'] for entry in check.values()):
        multiple, extension = train_cfg['extension_multiple'], {}
        for setting in SETTINGS:
            record = run_training(cfg, setting, pilot_dir(cfg, setting, lr, multiple), train_cfg['pilot_seed'], lr,
                                  base_budget * multiple)
            extension[setting] = validation_gain(cfg, record, base_budget * base_multiple, setting)

    pilot_best_val = {f'{setting}|{candidate:g}': pilot_logs[(setting, candidate)]['best_val']
                      for candidate in train_cfg['lr_grid'] for setting in SETTINGS}
    selected = dict(lr=lr, budget_multiple=multiple, total_updates=base_budget * multiple, **schedule,
                    check_base_to_pilot=check, extension_check=extension, pilot_best_val=pilot_best_val)
    write_json(selected, cfg.path('selection', 'training.json'))
    log(f"frozen: lr={lr:g}, {selected['total_updates']} updates")

    for setting in SETTINGS:
        for seed in train_cfg['seeds']:
            run_training(cfg, setting, run_dir(cfg, setting, seed), seed, lr, selected['total_updates'])

def stage_anchors(cfg):
    real = dataset(cfg, 'real')
    anchors = make_anchors(real['Xtr'], real['Mtr'], cfg['regularizer'])
    np.savez_compressed(cfg.path('prepared', 'anchors.npz'), **anchors)

def stage_regularize(cfg):
    selected = selection(cfg)
    anchors = anchors_(cfg)
    real = dataset(cfg, 'real')
    for weight in cfg['regularizer']['lambdas']:
        for seed in cfg['train']['seeds']:
            run_training(cfg, 'real', reg_dir(cfg, weight, seed), seed, selected['lr'], selected['total_updates'],
                         data=real, weight=weight, anchors=anchors)
