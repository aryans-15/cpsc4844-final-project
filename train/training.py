import time

import numpy as np
import torch

from train.constants import EVAL_BATCH, SD_FLOOR, SEQ_LEN
from train.files import log, write_json
from train.model import CausalCountTransformer, default_device, load_checkpoint, poisson_loss, save_checkpoint, shift
from train.regularizer import distance_matching_penalty

ANCHOR_SEED_OFFSET = 1000
SUBSET_SEED = 0

@torch.no_grad()
def evaluate(model, counts, mask, batch_size=EVAL_BATCH):
    was_training = model.training
    model.eval()
    total_loss, total_entries = 0.0, 0.0
    for start in range(0, len(counts), batch_size):
        inputs, targets, valid = shift(counts[start:start + batch_size], mask[start:start + batch_size])
        rates = model(inputs)
        weight = valid[..., None].float()
        per_entry = rates - targets.float() * torch.log(rates)
        total_loss += float((per_entry * weight).double().sum())
        total_entries += float(weight.sum()) * rates.shape[-1]
    model.train(was_training)
    return total_loss / total_entries

def build_model(train_counts, train_mask, model_cfg, device):
    features = torch.log1p(train_counts[train_mask].float())
    n_neurons = train_counts.shape[-1]
    model = CausalCountTransformer(n_neurons, max_len=SEQ_LEN, **model_cfg).to(device)
    model.set_norm(features.mean(0), features.std(0).clamp_min(SD_FLOOR))
    return model

class RunningLoss:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prediction = 0.0
        self.penalty = 0.0
        self.total = 0.0
        self.n_updates = 0

    def add(self, prediction, total, penalty=0.0):
        self.prediction += prediction
        self.total += total
        self.penalty += penalty
        self.n_updates += 1

def train(data, out_dir, seed, lr, total_updates, eval_every, steps_per_epoch, model_cfg, train_cfg, meta,
          anchors=None, weight=0.0, anchor_batch=128, warmup_epochs=3, device=None, log=log, init=None, eval_at=()):
    torch.manual_seed(seed)
    device = device or default_device()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_counts = torch.as_tensor(data['Xtr']).to(device)
    train_mask = torch.as_tensor(data['Mtr']).to(device)
    val_counts = torch.as_tensor(data['Xva']).to(device)
    val_mask = torch.as_tensor(data['Mva']).to(device)

    if init is None:
        model = build_model(train_counts, train_mask, model_cfg, device)
    else:
        model = load_checkpoint(init, device)[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=train_cfg['weight_decay'])
    batch_size = min(train_cfg['batch'], len(train_counts))

    n_monitored = train_cfg['train_eval_sequences']
    monitored = np.random.default_rng(SUBSET_SEED).permutation(len(train_counts))[:n_monitored]
    monitored = torch.as_tensor(np.sort(monitored)).to(device)
    batch_order = torch.Generator().manual_seed(seed)

    use_penalty = weight > 0
    if use_penalty:
        anchor_windows = torch.as_tensor(anchors['windows']).to(device)
        target_dist = torch.as_tensor(anchors['target_dist']).to(device) / float(anchors['target_mean'])
        anchor_order = torch.Generator().manual_seed(ANCHOR_SEED_OFFSET + seed)
        pair_index = torch.triu_indices(anchor_batch, anchor_batch, 1)

    record = dict(meta, seed=seed, lr=lr, weight=weight, total_updates=total_updates, eval_every=eval_every,
                  batch=batch_size, n_train_sequences=len(train_counts), data_id=str(data['data_id']),
                  device=str(device), n_parameters=sum(p.numel() for p in model.parameters()), history=[])
    best = dict(val=float('inf'), update=-1)
    running = RunningLoss()
    started_at = time.time()

    def checkpoint(update):
        row = dict(update=update,
                   train=evaluate(model, train_counts[monitored], train_mask[monitored]),
                   val=evaluate(model, val_counts, val_mask))
        if running.n_updates:
            row['minibatch_prediction'] = running.prediction / running.n_updates
            row['minibatch_total'] = running.total / running.n_updates
            if use_penalty:
                row['minibatch_penalty'] = running.penalty / running.n_updates
        running.reset()
        record['history'].append(row)
        if row['val'] < best['val']:
            best.update(val=row['val'], update=update)
            save_checkpoint(model, update, out_dir / 'best.pt', data_id=record['data_id'])

    model.train()
    update = 0
    checkpoint(update)
    while update < total_updates:
        permutation = torch.randperm(len(train_counts), generator=batch_order).to(device)
        for first in range(0, len(train_counts) - batch_size + 1, batch_size):
            batch = permutation[first:first + batch_size]
            inputs, targets, valid = shift(train_counts[batch], train_mask[batch])
            prediction_loss = poisson_loss(model(inputs), targets, valid)
            loss = prediction_loss
            penalty_value = 0.0

            if use_penalty:
                anchor_batch_index = torch.randperm(len(anchor_windows), generator=anchor_order)[:anchor_batch]
                anchor_batch_index = anchor_batch_index.to(device)
                _, activations = model(anchor_windows[anchor_batch_index], True)
                penalty = distance_matching_penalty(activations[-1][:, -1],
                                                    target_dist[anchor_batch_index][:, anchor_batch_index],
                                                    pair_index)
                if warmup_epochs:
                    warmup = min(1.0, (update // steps_per_epoch + 1) / warmup_epochs)
                else:
                    warmup = 1.0
                loss = prediction_loss + weight * warmup * penalty
                penalty_value = penalty.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg['grad_clip'])
            optimizer.step()
            update += 1
            running.add(prediction_loss.item(), loss.item(), penalty_value)

            if update % eval_every == 0 or update == total_updates or update in eval_at:
                checkpoint(update)
            if update in eval_at:
                save_checkpoint(model, update, out_dir / f'step{update}.pt', data_id=record['data_id'])
            if update == total_updates:
                break

    save_checkpoint(model, update, out_dir / 'last.pt', data_id=record['data_id'])
    record.update(best_val=best['val'], best_update=best['update'], init_val=record['history'][0]['val'],
                  final_val=record['history'][-1]['val'], seconds=time.time() - started_at)
    write_json(record, out_dir / 'log.json')
    log(f"{out_dir.name}: seed={seed} lr={lr} weight={weight} best_val={best['val']:.5f} "
        f"at update {best['update']}/{total_updates} ({record['seconds']:.0f}s)")
    return record
