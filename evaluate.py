import csv

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import torch

from train.constants import (
    ANALYSIS_SEED, EVAL_BATCH, KMEANS_N_INIT, KNN, KS, PCA_COMPONENTS, PCA_WINDOW_SEED, PHATE_LOG_EPS, POINT_SEEDS,
    PROBE_ALPHAS, RATE_FLOOR, SD_FLOOR, SEQ_LEN, SETTINGS, SPECTRAL_KNN, SPECTRAL_KS, T0, UNTRAINED_SEED_BASE,
    WINDOW, WINDOW_SEEDS, WITHIN_MIN_DIST_SD, WITHIN_MIN_GROUPS, WITHIN_MIN_POINTS, WITHIN_PAIRS)
from train.files import log, write_json
from train.hmm import forward_filter, next_pred
from train.model import CausalCountTransformer, default_device
from train.regularizer import (
    effective_rank, extract_windows, phate_operator, sample_windows, train_log1p_stats, window_descriptor,
    window_positions, window_reps)
from train.data import counts, dataset, n_targets
from train.predict import (
    constant_rates, hmm_rates, pooled, recent_history_rates, score, score_by_sequence, select_recent_history,
    training_mean, transformer_rates)
from train.stages import anchors_, groups, load_model, reg_dir, run_dir, selected_hmm

def hard_states(B):
    return np.argmax(B, axis=1)

def onehot_pair_distance(idx, ci, cj):
    return np.where(idx[ci] == idx[cj], 0.0, np.sqrt(2.0))

def safe_corr(a, b, min_sd=1e-12):
    if a.std() < min_sd or b.std() < min_sd:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])

def pair_dist(Z, ci, cj):
    return np.linalg.norm(Z[ci] - Z[cj], axis=1)

def within_state_pairs(idx, g, rng, min_points=WITHIN_MIN_POINTS, min_groups=WITHIN_MIN_GROUPS, n_pairs=WITHIN_PAIRS):
    out = {}
    for s in np.unique(idx):
        pts = np.where(idx == s)[0]
        gs = g[pts]
        _, counts = np.unique(gs, return_counts=True)
        if len(pts) < min_points or len(counts) < min_groups:
            continue
        n_elig = int((len(pts) ** 2 - (counts ** 2).sum()) // 2)
        a = pts[rng.integers(0, len(pts), 4 * n_pairs)]
        b = pts[rng.integers(0, len(pts), 4 * n_pairs)]
        keep = g[a] != g[b]
        out[int(s)] = dict(ci=a[keep][:n_pairs], cj=b[keep][:n_pairs], n_points=int(len(pts)), n_groups=int(len(counts)),
                           n_eligible_pairs=n_elig)
    return out

def within_state_agreement(R, B, pairs, min_sd=WITHIN_MIN_DIST_SD):
    per = {}
    for s, p in pairs.items():
        db = pair_dist(B, p['ci'], p['cj'])
        dr = pair_dist(R, p['ci'], p['cj'])
        degenerate = bool(db.std() < min_sd)
        per[s] = dict(corr=None if degenerate else safe_corr(dr, db), degenerate=degenerate, soft_dist_sd=float(db.std()),
                      soft_dist_mean=float(db.mean()), n_sampled=int(len(db)), n_points=p['n_points'], n_groups=p['n_groups'],
                      n_eligible_pairs=p['n_eligible_pairs'])
    vals = [v['corr'] for v in per.values() if v['corr'] is not None and not np.isnan(v['corr'])]
    agg = dict(mean_corr=float(np.mean(vals)) if vals else None, min_corr=float(np.min(vals)) if vals else None,
               max_corr=float(np.max(vals)) if vals else None, n_states_valid=len(vals), n_states_eligible=len(per),
               n_states_degenerate=int(sum(v['degenerate'] for v in per.values())))
    return per, agg

def hard_state_comparator(Btr, Bte):
    J = Btr.shape[1]
    itr, ite = hard_states(Btr), hard_states(Bte)
    bm = Btr.mean(0)
    means = np.tile(bm, (J, 1))
    for s in np.unique(itr):
        means[s] = Btr[itr == s].mean(0)
    pred = means[ite]
    return dict(r2_test=float(1 - ((pred - Bte) ** 2).sum() / ((Bte - bm) ** 2).sum()))

def causal_window_mean(X, c, t, window=None):
    cs = np.concatenate([np.zeros_like(X[:, :1], dtype=np.float64), np.cumsum(X, axis=1, dtype=np.float64)], axis=1)
    lo = np.zeros_like(t) if window is None else np.maximum(0, t - window + 1)
    return (cs[c, t + 1] - cs[c, lo]) / (t + 1 - lo)[:, None]

def fit_standardizer(Z, sd_floor=SD_FLOOR):
    return Z.mean(0), np.maximum(Z.std(0), sd_floor)

def hmm_forecast(B, hmm):
    return next_pred(B, hmm['A'], hmm['lam'])[1]

def leave_one_group_out(R, B, ci, cj, g):
    dr, db = pair_dist(R, ci, cj), pair_dist(B, ci, cj)
    full = float(np.corrcoef(dr, db)[0, 1])
    gi, gj = g[ci], g[cj]
    vals = {}
    for u in np.unique(g):
        k = (gi != u) & (gj != u)
        vals[int(u)] = float(np.corrcoef(dr[k], db[k])[0, 1])
    v = np.array(list(vals.values()))
    return dict(full=full, min=float(v.min()), max=float(v.max()), max_abs_change=float(np.abs(v - full).max()), n_groups=len(v), per_group=vals)

def pair_distances(Z, ci, cj):
    return np.linalg.norm(Z[ci] - Z[cj], axis=1)

def pair_stats(R, B, ci, cj):
    dr, db = pair_distances(R, ci, cj), pair_distances(B, ci, cj)
    if dr.std() < 1e-12 or db.std() < 1e-12:
        return dict(pearson=float('nan'), spearman=float('nan'))
    return dict(pearson=float(np.corrcoef(dr, db)[0, 1]), spearman=float(np.corrcoef(rankdata(dr), rankdata(db))[0, 1]))

def knn_overlap(R, B, g, ks=KNN):
    R, B = torch.as_tensor(R, dtype=torch.float32), torch.as_tensor(B, dtype=torch.float32)
    G = torch.as_tensor(g)
    same = G[:, None] == G[None]
    dR = torch.cdist(R, R).masked_fill(same, float('inf'))
    dB = torch.cdist(B, B).masked_fill(same, float('inf'))
    res = {}
    for k in ks:
        a, b = dR.topk(k, largest=False).indices, dB.topk(k, largest=False).indices
        res[k] = float(np.mean([len(set(x.tolist()) & set(y.tolist())) / k for x, y in zip(a, b)]))
    return res

def probe(Rtr, Btr, Rva, Bva, Rte, Bte, alphas=PROBE_ALPHAS):
    mu = Rtr.mean(0)
    Rtr, Rva, Rte = Rtr - mu, Rva - mu, Rte - mu
    bm = Btr.mean(0)
    U = Rtr.T @ Rtr
    s = np.trace(U) / U.shape[0]
    best = None
    for a in alphas:
        W = np.linalg.solve(U + a * s * np.eye(U.shape[0]), Rtr.T @ (Btr - bm))
        r2 = 1 - ((Rva @ W + bm - Bva) ** 2).sum() / ((Bva - bm) ** 2).sum()
        if best is None or r2 > best[0]:
            best = (r2, a, W)
    r2v, a, W = best
    return dict(r2_test=float(1 - ((Rte @ W + bm - Bte) ** 2).sum() / ((Bte - bm) ** 2).sum()), r2_val=float(r2v), alpha_rel=a)

def pca_fit(Rtr, n, random_state=0):
    from sklearn.decomposition import PCA
    return PCA(n, random_state=random_state).fit(Rtr)

def heldout_pca_cumulative(Rtr, Rte, n):
    axes = pca_fit(Rtr, n).components_
    E = np.asarray(Rte, float) - np.asarray(Rte, float).mean(0)
    return np.cumsum(((E @ axes.T) ** 2).sum(0)) / (E ** 2).sum()

def heldout_pca_variance(Rtr, Rte, n):
    return float(heldout_pca_cumulative(Rtr, Rte, n)[-1])

def belief_entropy(B):
    return -(B * np.log(np.maximum(B, 1e-12))).sum(-1)

def points(M, rng, n):
    c, t = np.where(M[:, :SEQ_LEN] & (np.arange(SEQ_LEN)[None] >= T0))
    sel = rng.permutation(len(c))[:n]
    return c[sel], t[sel]

def filter_beliefs(hmm, X, M):
    return forward_filter(X.astype(float), hmm['pi'], hmm['A'], hmm['lam'], M)[0][:, :SEQ_LEN]

@torch.no_grad()

def get_reps(model, X, M, c, t, device, batch=EVAL_BATCH):
    model.eval()
    out = {f'L{l}': np.zeros((len(c), model.cfg['d']), np.float32) for l in range(model.cfg['layers'] + 1)}
    uc = np.unique(c)
    for i in range(0, len(uc), batch):
        cc = uc[i:i + batch]
        _, acts = model(torch.as_tensor(X[cc, :SEQ_LEN]).to(device), True)
        m = np.isin(c, cc)
        pos = np.searchsorted(cc, c[m])
        for l, a in enumerate(acts):
            out[f'L{l}'][m] = a.cpu().numpy()[pos, t[m]]
    return out

def untrained_model(ckpt, seed, device):
    torch.manual_seed(UNTRAINED_SEED_BASE + seed)
    m = CausalCountTransformer(**ckpt['cfg']).to(device)
    m.load_state_dict({**m.state_dict(), **{k: v for k, v in ckpt['sd'].items() if k in ('mu', 'sd')}})
    return m

@torch.no_grad()

def current_obs_features(model, X, c, t, device):
    return model.features(torch.as_tensor(X[c, t]).to(device)).cpu().numpy()

def position_onehot(t):
    return np.eye(SEQ_LEN, dtype=np.float32)[t]

def shuffle_beliefs_within_position(B, t, rng):
    Bsh = B.copy()
    for tt in np.unique(t):
        ix = np.where(t == tt)[0]
        Bsh[ix] = B[rng.permutation(ix)]
    return Bsh

def cross_sequence_pairs(g, n, rng):
    ci = rng.integers(0, len(g), 4 * n)
    cj = rng.integers(0, len(g), 4 * n)
    k = g[ci] != g[cj]
    return ci[k][:n], cj[k][:n]

def diffusion_coords(Z, kmax, knn=SPECTRAL_KNN):
    from scipy.sparse.linalg import eigsh
    from sklearn.neighbors import NearestNeighbors
    D, I = NearestNeighbors(n_neighbors=knn + 1).fit(Z).kneighbors(Z)
    bw = np.maximum(D[:, -1], 1e-8)
    rows = np.repeat(np.arange(len(Z)), knn)
    W = sp.csr_matrix((np.exp(-(D[:, 1:].ravel() / bw[rows]) ** 2), (rows, I[:, 1:].ravel())), shape=(len(Z),) * 2)
    W = (W + W.T) / 2
    dg = np.asarray(W.sum(1)).ravel()
    S = sp.diags(dg ** -.5) @ W @ sp.diags(dg ** -.5)
    lam, v = eigsh(S, k=kmax + 1, which='LA', v0=np.ones(len(Z)))
    order = np.argsort(-lam)
    lam, v = lam[order], v[:, order]
    return (dg[:, None] ** -.5 * v * lam[None])[:, 1:]

def spectral_labels(Z, ks=SPECTRAL_KS):
    from sklearn.cluster import KMeans
    psi = diffusion_coords(Z, max(ks))
    return {k: KMeans(k, n_init=5, random_state=0).fit_predict(psi[:, :k]) for k in ks}

def point_sets(ds, hmm, groups_te, n_test, n_val, n_train):
    P = {}
    for sp, n in (('te', n_test), ('va', n_val), ('tr', n_train)):
        X, M = ds[f'X{sp}'], ds[f'M{sp}']
        c, t = points(M, np.random.default_rng(POINT_SEEDS[sp]), n)
        P[sp] = dict(X=X, M=M, c=c, t=t, B=filter_beliefs(hmm, X, M)[c, t])
    P['te']['g'] = np.asarray(groups_te)[P['te']['c']]
    return P

def reps(model, P, device):
    out = {sp: get_reps(model, P[sp]['X'], P[sp]['M'], P[sp]['c'], P[sp]['t'], device) for sp in P}
    return {layer: {sp: out[sp][layer] for sp in P} for layer in out['te']}

class Reference:

    def __init__(self, P, n_pairs, within_min_points=WITHIN_MIN_POINTS):
        te = P['te']
        self.P = P
        rng = np.random.default_rng(ANALYSIS_SEED)
        self.ci, self.cj = cross_sequence_pairs(te['g'], n_pairs, rng)
        self.shuffled = shuffle_beliefs_within_position(te['B'], te['t'], rng)
        self.hard = hard_states(te['B'])
        self.within = within_state_pairs(self.hard, te['g'], np.random.default_rng(ANALYSIS_SEED + 7),
                                           min_points=within_min_points)
        self.knn_subset = np.random.default_rng(ANALYSIS_SEED + 11).permutation(len(te['c']))
        self.belief_labels = {}
        distinct = len(np.unique(P['tr']['B'].round(6), axis=0))
        for k in KS:
            if distinct >= k:
                km = KMeans(k, n_init=KMEANS_N_INIT, random_state=0).fit(P['tr']['B'])
                self.belief_labels[k] = km.predict(te['B'])

    def clusters(self, R):
        return {k: KMeans(k, n_init=KMEANS_N_INIT, random_state=0).fit(R['tr']).predict(R['te']) for k in self.belief_labels}

    def evaluate(self, R, n_knn, cluster=True, loo=False):
        P, te, ci, cj = self.P, self.P['te'], self.ci, self.cj
        Rte = R['te']
        res = dict(pairs=pair_stats(Rte, te['B'], ci, cj))
        res['pairs_hard'] = safe_corr(pair_dist(Rte, ci, cj), onehot_pair_distance(self.hard, ci, cj))
        res['pairs_shuffled_belief'] = safe_corr(pair_dist(Rte, ci, cj), pair_dist(self.shuffled, ci, cj))
        res['probe'] = probe(R['tr'], P['tr']['B'], R['va'], P['va']['B'], Rte, te['B'])
        per, agg = within_state_agreement(Rte, te['B'], self.within)
        res['within_state'] = dict(aggregate=agg, per_state=per)
        labels = None
        if cluster:
            sub = self.knn_subset[:n_knn]
            res['knn'] = knn_overlap(Rte[sub], te['B'][sub], te['g'][sub])
            labels = self.clusters(R)
            res['kmeans_ari'] = {k: float(adjusted_rand_score(self.belief_labels[k], v)) for k, v in labels.items()}
            res['kmeans_ari_vs_hard_state'] = {k: float(adjusted_rand_score(self.hard, v)) for k, v in labels.items()}
        if R['tr'].shape[1] > 1:
            n_comp = min(PCA_COMPONENTS, R['tr'].shape[1])
            res['pca_heldout_cumulative_variance'] = heldout_pca_cumulative(R['tr'], R['te'], n_comp).tolist()
        if loo:
            r = leave_one_group_out(Rte, te['B'], ci, cj, te['g'])
            r.pop('per_group')
            res['leave_one_group_out'] = r
        return res

def history_spaces(P):
    out = {}
    for w, name in ((WINDOW, 'mean8'), (None, 'mean_all')):
        raw = {sp: causal_window_mean(P[sp]['X'], P[sp]['c'], P[sp]['t'], w) for sp in P}
        mu, sd = fit_standardizer(raw['tr'])
        out[name] = {sp: ((raw[sp] - mu) / sd).astype(np.float32) for sp in P}
    return out

def model_agreement(ref, a, b, la, lb):
    da, db = pair_dist(a['te'], ref.ci, ref.cj), pair_dist(b['te'], ref.ci, ref.cj)
    return dict(pearson=safe_corr(da, db), spearman=safe_corr(rankdata(da), rankdata(db)),
                kmeans_ari={k: float(adjusted_rand_score(la[k], lb[k])) for k in la})

def analyze_domain(domain, ds, hmm, groups_te, trained, norm_ckpt, cfg, sizes, device, points_path):
    P = point_sets(ds, hmm, groups_te, *sizes)
    ref = Reference(P, cfg['n_pairs'], cfg['within_min_points'])
    np.savez(points_path, **{f'{sp}_{k}': P[sp][k] for sp in P for k in ('c', 't')}, te_group=P['te']['g'],
             pair_i=ref.ci, pair_j=ref.cj)
    te = P['te']
    H, maxp = belief_entropy(te['B']), te['B'].max(1)
    res = dict(domain=domain, n_points={sp: int(len(P[sp]['c'])) for sp in P}, n_pairs=int(len(ref.ci)),
               concentration=dict(entropy_mean=float(H.mean()), max_probability_mean=float(maxp.mean()),
                                  fraction_over_0_9=float((maxp >= 0.9).mean()), fraction_over_0_99=float((maxp >= 0.99).mean()),
                                  argmax_counts=np.bincount(ref.hard, minlength=te['B'].shape[1]).tolist()),
               soft_vs_hard_pair_correlation=safe_corr(pair_dist(te['B'], ref.ci, ref.cj),
                                                         onehot_pair_distance(ref.hard, ref.ci, ref.cj)),
               hard_state_only_probe_r2=hard_state_comparator(P['tr']['B'], te['B'])['r2_test'], spaces={})
    belief_spaces = {sp: P[sp]['B'] for sp in P}
    res['belief_pca_heldout_cumulative_variance'] = heldout_pca_cumulative(
        P['tr']['B'], te['B'], min(PCA_COMPONENTS, P['tr']['B'].shape[1])).tolist()

    kept, labels, spectral_input = {}, {}, {}

    def add(name, R, **kw):
        res['spaces'][name] = ref.evaluate(R, cfg['n_knn'], **kw)
        log(f"{domain} {name}: r={res['spaces'][name]['pairs']['pearson']:.3f} probe={res['spaces'][name]['probe']['r2_test']:.3f}")

    for name, model in trained.items():
        layers = reps(model, P, device)
        for layer, R in layers.items():
            add(f'{name}_{layer}', R, loo=(layer == 'L2' and domain == 'real'))
        for layer in ('L1', 'L2'):
            kept[f'{name}_{layer}'] = layers[layer]
            labels[f'{name}_{layer}'] = ref.clusters(layers[layer])
        spectral_input[f'{name}_L2'] = layers['L2']['te']
    for s in range(cfg['n_untrained']):
        layers = reps(untrained_model(norm_ckpt, s, device), P, device)
        for layer, R in layers.items():
            add(f'untrained{s}_{layer}', R)
        spectral_input[f'untrained{s}_L2'] = layers['L2']['te']
        if s < 2:
            kept[f'untrained{s}_L2'], labels[f'untrained{s}_L2'] = layers['L2'], ref.clusters(layers['L2'])
    norm_model = untrained_model(norm_ckpt, 0, device)
    current = {sp: current_obs_features(norm_model, P[sp]['X'], P[sp]['c'], P[sp]['t'], device) for sp in P}
    add('current_obs', current)
    spectral_input['current_obs'] = current['te']
    add('position_only', {sp: position_onehot(P[sp]['t']) for sp in P})
    for name, R in history_spaces(P).items():
        add(name, R)
    add('hmm_forecast', {sp: hmm_forecast(P[sp]['B'], hmm) for sp in P}, cluster=False)
    add('soft_belief', belief_spaces, cluster=False)

    names = [n for n in kept if not n.startswith('untrained')]
    res['direct'] = {}
    for layer in ('L1', 'L2'):
        chosen = [n for n in names if n.endswith(layer)]
        for i, a in enumerate(chosen):
            for b in chosen[i + 1:]:
                res['direct'][f'{a}|{b}'] = model_agreement(ref, kept[a], kept[b], labels[a], labels[b])
    for a in [n for n in names if n.endswith('L2')]:
        res['direct'][f'{a}|untrained0_L2'] = model_agreement(ref, kept[a], kept['untrained0_L2'], labels[a], labels['untrained0_L2'])
    if 'untrained1_L2' in kept:
        res['direct']['untrained0_L2|untrained1_L2'] = model_agreement(
            ref, kept['untrained0_L2'], kept['untrained1_L2'], labels['untrained0_L2'], labels['untrained1_L2'])

    sub = slice(0, cfg['spectral_points'])
    belief = spectral_labels(te['B'][sub])
    res['spectral_ari'] = {n: {k: float(adjusted_rand_score(belief[k], v)) for k, v in spectral_labels(Z[sub]).items()}
                           for n, Z in spectral_input.items()}
    return res, P

def embeddings(domain, P, models, norm_ckpt, n_show, phate_knn, device):
    import phate
    te = P['te']
    c, t = te['c'][:n_show], te['t'][:n_show]
    spaces = {'belief': te['B'][:n_show]}
    for name, model in models.items():
        R = get_reps(model, te['X'], te['M'], c, t, device)
        spaces[f'{name}_L1'], spaces[f'{name}_L2'] = R['L1'], R['L2']
    out = {f'{domain}_state': te['B'][:n_show].argmax(1)}
    for name, Z in spaces.items():
        out[f'{domain}_phate_{name}'] = phate.PHATE(n_components=2, knn=min(phate_knn, len(Z) - 2), t='auto', random_state=0,
                                                    verbose=0, n_jobs=4).fit_transform(Z)
    return out

class TargetExtension:
    def __init__(self, real, anchors, params):
        from sklearn.decomposition import PCA
        self.mu, self.sd = train_log1p_stats(real['Xtr'], real['Mtr'])
        desc = window_descriptor(anchors['windows'], self.mu, self.sd)
        self.pca = PCA(int(anchors['n_pca']), random_state=0).fit(desc)
        self.t = int(anchors['optimal_t'])
        self.op = phate_operator(self.pca.transform(desc), params, self.t, n_jobs=2)
        self.Pt1 = np.linalg.matrix_power(self.op.diff_op, self.t - 1)
        U = -np.log(self.op.diff_op @ self.Pt1 + PHATE_LOG_EPS)
        _, Ua = self(anchors['windows'][:500])
        m = len(Ua)
        self.audit = dict(refit_potential_max_abs_difference=float(np.abs(U - anchors['potential']).max()),
                          extension_vs_saved_on_anchors_spearman=float(spearmanr(pdist(Ua), pdist(anchors['potential'][:m]))[0]))

    def features(self, windows):
        return self.pca.transform(window_descriptor(windows, self.mu, self.sd))

    def __call__(self, windows):
        tr = self.op.graph.extend_to_data(self.features(windows))
        tr = np.asarray(tr.todense()) if hasattr(tr, 'todense') else np.asarray(tr)
        return tr, -np.log(tr @ self.Pt1 + PHATE_LOG_EPS)

def window_next_bin_set(X, M):
    c, t = window_positions(M)
    keep = M[c, t + 1]
    c, t = c[keep], t[keep]
    return extract_windows(X, c, t), X[c, t + 1].astype(float)

def window_loss(rates, targets):
    r = np.maximum(rates, RATE_FLOOR)
    return float((r - targets * np.log(r)).mean())

def concentration(R):
    s = np.linalg.svd(R - R.mean(0), compute_uv=False) ** 2
    return dict(top2_variance=float(s[:2].sum() / s.sum()), effective_rank=effective_rank(R))

def window_belief(hmm, windows):
    return forward_filter(windows.astype(float), hmm['pi'], hmm['A'], hmm['lam'])[0]

def pair_pearson_all(a, b):
    return float(np.corrcoef(pdist(a), pdist(b))[0, 1])

def window_pca_train(real, n):
    return sample_windows(real['Xtr'], real['Mtr'], n, PCA_WINDOW_SEED)[0]

def evaluate_windows(models, real, anchors, hmm, ext, n_windows, train_mean, device, n_pca_train):
    sets = {}
    for name, sp in (('val', 'va'), ('test', 'te')):
        w, _, _ = sample_windows(real[f'X{sp}'], real[f'M{sp}'], n_windows, WINDOW_SEEDS[name])
        _, U = ext(w)
        sets[name] = dict(windows=w, target=pdist(U), belief=window_belief(hmm, w)[:, -1])
    all_windows, targets = window_next_bin_set(real['Xte'], real['Mte'])
    _, hmm_mean = next_pred(window_belief(hmm, all_windows)[:, -1], hmm['A'], hmm['lam'])
    fit_windows = window_pca_train(real, n_pca_train)
    res = dict(n_prediction_windows=int(len(all_windows)), n_pca_train_windows=int(len(fit_windows)),
               prediction_references=dict(constant=window_loss(np.broadcast_to(train_mean, targets.shape), targets),
                                          hmm=window_loss(hmm_mean, targets)),
               target_top2_variance=concentration(anchors['potential'].astype(float))['top2_variance'],
               input_descriptor_target_spearman={n: float(spearmanr(pdist(ext.features(s['windows'])), s['target'])[0])
                                                 for n, s in sets.items()},
               models={})
    sub = np.random.default_rng(0).permutation(len(anchors['windows']))[:800]
    anchor_target = pdist(anchors['potential'][sub])
    for name, model in models.items():
        r = dict(train_anchor_target_spearman=float(spearmanr(pdist(window_reps(model, anchors['windows'][sub], device)), anchor_target)[0]))
        fit_reps = window_reps(model, fit_windows, device)
        for split, s in sets.items():
            h = window_reps(model, s['windows'], device)
            d = pdist(h)
            r[split] = dict(target_spearman=float(spearmanr(d, s['target'])[0]),
                            target_pearson=float(np.corrcoef(d, s['target'])[0, 1]),
                            belief_pearson=pair_pearson_all(h, s['belief']), effective_rank=concentration(h)['effective_rank'],
                            top2_variance_train_axes=heldout_pca_variance(fit_reps, h, 2))
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(all_windows), 2048):
                out.append(model(torch.as_tensor(all_windows[i:i + 2048]).to(device))[:, -1].cpu().numpy().astype(float))
        r['test_next_bin_loss'] = window_loss(np.concatenate(out), targets)
        res['models'][name] = r
    return res

def evaluate_histories(models, ref, ext, n_windows, n_knn, device):
    P, te = ref.P, ref.P['te']
    take = np.random.default_rng(5).permutation(len(te['c']))[:n_windows]
    windows = extract_windows(te['X'], te['c'][take], te['t'][take])
    _, U = ext(windows)
    target = pdist(U)
    res = {}
    for name, model in models.items():
        R = reps(model, P, device)['L2']
        r = ref.evaluate(R, n_knn)
        r.pop('within_state')
        r['target_spearman'] = float(spearmanr(pdist(R['te'][take]), target)[0])
        r['effective_rank'] = concentration(R['te'])['effective_rank']
        r['top2_variance_train_axes'] = heldout_pca_variance(R['tr'], R['te'], 2)
        res[name] = r
    return res

def stage_evaluate(cfg):
    device = default_device()
    hmm = selected_hmm(cfg)
    c = counts(cfg)
    data = {s: dataset(cfg, s) for s in SETTINGS}
    seeds = cfg['train']['seeds']
    models = {s: [load_model(run_dir(cfg, s, k), device)[0] for k in seeds] for s in SETTINGS}
    mean = {s: training_mean(data[s]['Xtr'], data[s]['Mtr']) for s in SETTINGS}
    b = cfg['baselines']
    recent = {s: select_recent_history(mean[s], data[s]['Xva'], data[s]['Mva'], b['windows'], b['alphas']) for s in SETTINGS}
    res = dict(recent_history_choice={s: {k: v for k, v in recent[s].items() if k != 'grid'} for s in SETTINGS},
               domains={})
    res['validation_references'] = {}
    for s in SETTINGS:
        Xv, Mv = data[s]['Xva'], data[s]['Mva']
        res['validation_references'][s] = dict(
            constant=score(constant_rates(mean[s], Xv), Xv, Mv), recent=recent[s]['val'],
            hmm=score(hmm_rates(hmm, Xv, Mv)[0], Xv, Mv))
    rows = []
    for domain in SETTINGS:
        X, M = data[domain]['Xte'], data[domain]['Mte']
        g = groups(domain, data[domain], c)
        unit = np.unique(g)
        hmm_mean, mixture = hmm_rates(hmm, X, M)
        methods = []
        for s in SETTINGS:
            methods.append((f'constant|{s}', constant_rates(mean[s], X)))
            methods.append((f'recent|{s}', recent_history_rates(mean[s], X, recent[s]['window'], recent[s]['alpha'])))
            methods += [(f'transformer|{s}|{k}', transformer_rates(m, X, device)) for k, m in zip(seeds, models[s])]
        methods.append(('hmm|real', hmm_mean))
        scores, mse, group_scores = {}, {}, {}
        for name, rates in methods:
            loss, n = score_by_sequence(rates, X, M)
            scores[name] = pooled(loss, n)
            lg = np.array([loss[g == u].sum() for u in unit])
            ng = np.array([n[g == u].sum() for u in unit])
            group_scores[name] = lg / ng
            rows += [(domain, int(u), name, float(v), int(k)) for u, v, k in zip(unit, lg / ng, ng)]
            if domain == 'synthetic':
                v = M[:, 1:, None]
                mse[name] = float((((rates - hmm_mean) ** 2) * v).sum() / (v.sum() * X.shape[2]))
        entry = dict(n_sequences=int(len(X)), n_units=int(len(unit)), n_targets=n_targets(M), scores=scores,
                     hmm_mixture_nll_per_bin=mixture, summary={}, paired={})
        for s in SETTINGS:
            v = [scores[f'transformer|{s}|{k}'] for k in seeds]
            entry['summary'][s] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, per_seed=v)
        seed_mean = {s: np.mean([group_scores[f'transformer|{s}|{k}'] for k in seeds], axis=0) for s in SETTINGS}
        pairs = {'synthetic-trained minus recordings-trained': seed_mean['synthetic'] - seed_mean['real']}
        for s in SETTINGS:
            for base in (f'constant|{s}', f'recent|{s}', 'hmm|real'):
                pairs[f'transformer|{s} minus {base}'] = seed_mean[s] - group_scores[base]
        for name, d in pairs.items():
            q1, med, q3 = np.percentile(d, [25, 50, 75])
            entry['paired'][name] = dict(mean=float(d.mean()), median=float(med), q1=float(q1), q3=float(q3),
                                         fraction_positive=float((d > 0).mean()), n=int(len(d)))
        if domain == 'synthetic':
            entry['mse_to_hmm_conditional_mean'] = mse
            denom = scores['constant|synthetic'] - scores['hmm|real']
            if denom > 0:
                entry['fraction_of_constant_to_hmm_gap'] = {
                    s: float((scores['constant|synthetic'] - entry['summary'][s]['mean']) / denom) for s in SETTINGS}
        res['domains'][domain] = entry
        for name in sorted(scores):
            log(f'test {domain:9s} {name:28s} {scores[name]:.5f}')
    write_json(res, cfg.path('results', 'prediction.json'))
    with open(cfg.path('results', 'prediction_by_sequence.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['test_domain', 'trial_id_or_sequence', 'method', 'score', 'n_scored_values'])
        w.writerows(rows)

def point_budget(cfg):
    a = cfg['analysis']
    M = dataset(cfg, 'real')['Mte']
    n_test = int((M[:, :SEQ_LEN] & (np.arange(SEQ_LEN)[None] >= T0)).sum())
    return min(n_test, a['n_test_points']), a['n_val_points'], a['n_train_points']

def stage_geometry(cfg):
    device = default_device()
    hmm = selected_hmm(cfg)
    c = counts(cfg)
    data = {s: dataset(cfg, s) for s in SETTINGS}
    seeds = cfg['train']['seeds']
    loaded = {s: [load_model(run_dir(cfg, s, k), device) for k in seeds] for s in SETTINGS}
    trained = {f'{s}_s{k}': m for s in SETTINGS for k, (m, _) in zip(seeds, loaded[s])}
    a = cfg['analysis']
    for domain in SETTINGS:
        res, P = analyze_domain(domain, data[domain], hmm, groups(domain, data[domain], c), trained, loaded[domain][0][1], a,
                                point_budget(cfg), device, cfg.path('results', f'points_{domain}.npz'))
        write_json(res, cfg.path('results', f'geometry_{domain}.json'))
        own = {f's{k}': m for k, (m, _) in zip(seeds, loaded[domain])}
        cache = embeddings(domain, P, own, loaded[domain][0][1], a['show_points'], a['phate_knn'], device)
        np.savez_compressed(cfg.path('results', f'embeddings_{domain}.npz'), **cache)

def stage_regeval(cfg):
    device = default_device()
    hmm = selected_hmm(cfg)
    c, real, an = counts(cfg), dataset(cfg, 'real'), anchors_(cfg)
    seeds = cfg['train']['seeds']
    weights = [0] + list(cfg['regularizer']['lambdas'])
    models = {f'{w}|{k}': load_model(reg_dir(cfg, w, k), device)[0] for w in weights for k in seeds}
    reg, a = cfg['regularizer'], cfg['analysis']
    ext = TargetExtension(real, an, reg)
    g = groups('real', real, c)
    mean = training_mean(real['Xtr'], real['Mtr'])
    res = dict(weights=weights, seeds=seeds, extension_audit=ext.audit, diffusion_time=int(an['optimal_t']))
    res['windows'] = evaluate_windows(models, real, an, hmm, ext, reg['heldout_windows'], mean, device, a['n_train_points'])
    P = point_sets(real, hmm, g, *point_budget(cfg))
    ref = Reference(P, a['n_pairs'], a['within_min_points'])
    res['histories'] = evaluate_histories(models, ref, ext, reg['heldout_windows'], a['n_knn'], device)
    unit = np.unique(g)
    per_trial, pooled_by_model = {}, {}
    for name, model in models.items():
        loss, n = score_by_sequence(transformer_rates(model, real['Xte'], device), real['Xte'], real['Mte'])
        pooled_by_model[name] = pooled(loss, n)
        per_trial[name] = np.array([loss[g == u].sum() / n[g == u].sum() for u in unit])
        res['histories'][name]['test_next_bin_loss'] = pooled_by_model[name]
    res['trial_ids'] = unit.tolist()
    res['trial_differences'] = {}
    for w in weights[1:]:
        d = np.mean([per_trial[f'{w}|{k}'] - per_trial[f'0|{k}'] for k in seeds], axis=0)
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        res['trial_differences'][str(w)] = dict(per_trial=d.tolist(), median=float(med), q1=float(q1), q3=float(q3),
                                                fraction_higher=float((d > 0).mean()),
                                                pooled_difference_per_seed=[pooled_by_model[f'{w}|{k}'] - pooled_by_model[f'0|{k}'] for k in seeds])
    write_json(res, cfg.path('results', 'regularization.json'))
