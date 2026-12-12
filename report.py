import matplotlib
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfWriter

from train.constants import KS
from train.files import read_json

PLOT_ORDER = ('synthetic', 'real')
NAME = {'real': 'Recorded data', 'synthetic': 'Synthetic'}

def n_units(cfg):
    return int(np.load(cfg.path('prepared', 'real.npz'))['Xtr'].shape[-1])

def geometry(cfg):
    return {d: read_json(cfg.path('results', f'geometry_{d}.json')) for d in PLOT_ORDER}

def spaces(res, pattern, seeds):
    if '{k}' not in pattern:
        return [res['spaces'][pattern]]
    return [res['spaces'][pattern.format(k=k)] for k in seeds if pattern.format(k=k) in res['spaces']]

def stat(entries, getter):
    v = np.array([x for x in (getter(e) for e in entries) if x is not None], float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float('nan'), 0.0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0

def pearson(e):
    return e['pairs']['pearson']

def ari(k):
    return lambda e: e.get('kmeans_ari', {}).get(str(k))

matplotlib.use('Agg')

RED, BLUE, GREY, DARK, INK = '#c0392b', '#2c7fb8', '#888888', '#4d4d4d', '#1a1a1a'
WIDTH = 5.5
COLOR = {'synthetic': BLUE, 'real': RED}
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False,
         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
         'errorbar.capsize': 3, 'lines.linewidth': 1.3, 'lines.markersize': 4}

def save(cfg, fig, name, wspace=0.08, hspace=None):
    if fig.get_layout_engine() is not None:
        fig.get_layout_engine().set(wspace=wspace, **({} if hspace is None else {'hspace': hspace}))
    fig.savefig(cfg.path('figures', f'{name}.pdf'), dpi=300, metadata={'CreationDate': None})
    fig.savefig(cfg.path('figures', f'{name}.png'), dpi=200)
    plt.close(fig)

def fig_schematic(cfg):
    K = read_json(cfg.path('hmm', 'selected.json'))['K']
    W, H, B = 396, 128, 16
    fig = plt.figure(figsize=(W / 72, (H + B) / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(-B, H)
    ax.axis('off')

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=3',
                                    fc=matplotlib.colors.to_rgba(color, 0.09), ec=color, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8, color=INK, linespacing=1.2)

    def arrow(points, color):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, lw=1.0, solid_capstyle='butt')
        (px, py), (x, y) = points[-2], points[-1]
        d = np.array([x - px, y - py], float) / np.hypot(x - px, y - py)
        n = np.array([-d[1], d[0]])
        ax.add_patch(Polygon([(x, y), np.array([x, y]) - 4.5 * d + 2.2 * n, np.array([x, y]) - 4.5 * d - 2.2 * n], color=color, lw=0))

    def head(y, text, color):
        ax.text(342, y, text, ha='center', va='bottom', fontsize=8, fontweight='bold', color=color)

    box(2, 52, 66, 28, 'Training\nrecordings', DARK)
    box(92, 93, 74, 24, f'Fitted HMM\n{K} states', BLUE)
    box(186, 93, 74, 24, 'Sampled\nsequences', BLUE)
    box(292, 93, 100, 24, 'Transformer\nprediction loss', BLUE)
    head(118, 'Synthetic training', BLUE)
    arrow([(68, 76), (80, 76), (80, 105), (92, 105)], BLUE)
    arrow([(166, 105), (186, 105)], BLUE)
    arrow([(260, 105), (292, 105)], BLUE)
    box(292, 55, 100, 23, 'Transformer\nprediction loss', RED)
    head(79, 'Recorded-data training', RED)
    arrow([(68, 66), (292, 66)], RED)
    box(92, 13, 74, 24, '8-bin\nwindows', DARK)
    box(186, 13, 74, 24, 'PHATE potential\ndistances', DARK)
    box(292, 9, 100, 31, 'Transformer\nprediction loss\n+ geometric loss', DARK)
    head(41.5, 'Regularized training', DARK)
    arrow([(68, 56), (80, 56), (80, 25), (92, 25)], DARK)
    arrow([(166, 25), (186, 25)], DARK)
    arrow([(260, 25), (292, 25)], DARK)
    arrow([(20, 52), (20, 2), (342, 2), (342, 9)], RED)
    ax.text(181, -2.5, 'recorded sequences for prediction', ha='center', va='top', fontsize=8, color=RED)
    save(cfg, fig, 'fig_schematic')

def _scatter(ax, P, state, s):
    ax.scatter(P[:, 0], P[:, 1], c=state, s=s, cmap='tab20', vmin=0, vmax=19, rasterized=True, linewidths=0)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#d0d0d0')
        sp.set_linewidth(0.6)

def _embeddings(cfg):
    return {d: dict(np.load(cfg.path('results', f'embeddings_{d}.npz'))) for d in PLOT_ORDER}

def fig_embeddings(cfg):
    E = _embeddings(cfg)
    K = read_json(cfg.path('hmm', 'selected.json'))['K']
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 2.75), layout='constrained')
    first = cfg['train']['seeds'][0]
    cols = (('belief', 'HMM belief'), (f's{first}_L2', 'Transformer, final layer'))
    for r, d in enumerate(PLOT_ORDER):
        for j, (name, title) in enumerate(cols):
            _scatter(ax[r, j], E[d][f'{d}_phate_{name}'], E[d][f'{d}_state'], 3)
            if r == 0:
                ax[r, j].set_title(title)
        ax[r, 0].set_ylabel(NAME[d], fontsize=9, color=COLOR[d], fontweight='bold')
    cm = plt.get_cmap('tab20')
    handles = [Line2D([], [], marker='o', ls='', ms=4.5, color=cm(k / 19), label=str(k)) for k in range(K)]
    fig.legend(handles=handles, loc='outside lower center', ncols=K, handletextpad=0.0, columnspacing=0.35, handlelength=1.1,
               title='most probable HMM state', title_fontsize=8, borderaxespad=0.1)
    save(cfg, fig, 'fig_embeddings')

def fig_embedding_grid(cfg):
    E = _embeddings(cfg)
    seeds = cfg['train']['seeds']
    names = [('belief', 'HMM belief'), (f's{seeds[0]}_L1', f'L1, seed {seeds[0]}')] + [(f's{k}_L2', f'L2, seed {k}') for k in seeds]
    fig, ax = plt.subplots(2, len(names), figsize=(WIDTH, 2.4), layout='constrained')
    for r, d in enumerate(PLOT_ORDER):
        for j, (name, title) in enumerate(names):
            _scatter(ax[r, j], E[d][f'{d}_phate_{name}'], E[d][f'{d}_state'], 1.2)
            if r == 0:
                ax[r, j].set_title(title, fontsize=8.5)
        ax[r, 0].set_ylabel(NAME[d], fontsize=8.5)
    save(cfg, fig, 'fig_embedding_grid')

def fig_pca(cfg):
    G, seeds = geometry(cfg), cfg['train']['seeds']
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout='constrained', sharey=True)
    for a, d in zip(ax, PLOT_ORDER):
        belief = np.array(G[d]['belief_pca_heldout_cumulative_variance'])
        tr = np.stack([G[d]['spaces'][f'{d}_s{k}_L2']['pca_heldout_cumulative_variance'] for k in seeds])
        un = np.array(G[d]['spaces']['untrained0_L2']['pca_heldout_cumulative_variance'])
        a.plot(np.arange(1, len(belief) + 1), 100 * belief, color=INK, marker='o', ms=3, label='HMM belief')
        a.errorbar(np.arange(1, tr.shape[1] + 1), 100 * tr.mean(0), 100 * tr.std(0, ddof=1), color=COLOR[d], marker='o', ms=3,
                   capsize=2, label='transformer')
        a.plot(np.arange(1, len(un) + 1), 100 * un, color=GREY, ls=':', marker='o', ms=3, label='untrained')
        a.set_title(NAME[d])
        a.set_xlabel('principal components')
        a.set_ylim(0, 102)
        a.set_xticks([1, 4, 8, 12, 16])
    ax[0].set_ylabel('held-out variance (%)')
    handles = [Line2D([], [], color=INK, marker='o', ms=3, label='HMM belief'),
               Line2D([], [], color=DARK, marker='o', ms=3, label='transformer (coloured by panel)'),
               Line2D([], [], color=GREY, ls=':', marker='o', ms=3, label='untrained')]
    fig.legend(handles=handles, loc='outside lower center', ncols=3)
    save(cfg, fig, 'fig_pca')

def _ks(G, seeds):
    return [k for k in KS if str(k) in G['real']['spaces'][f'real_s{seeds[0]}_L2']['kmeans_ari']]

def fig_geometry(cfg):
    G, seeds = geometry(cfg), cfg['train']['seeds']
    untrained = range(cfg['analysis']['n_untrained'])
    bar_spaces = [('{d}_s{k}_L0', 'L0'), ('{d}_s{k}_L1', 'L1'), ('{d}_s{k}_L2', 'L2'), ('untrained{k}_L2', 'untr.\nL2'),
              ('current_obs', 'current\nbin'), ('mean8', '8-bin\nmean'), ('mean_all', 'all-bin\nmean')]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout='constrained', gridspec_kw=dict(width_ratios=[1.5, 1]))
    ks = _ks(G, seeds)
    low, high = 0.0, 0.0
    for i, d in enumerate(PLOT_ORDER):
        vals = []
        for pat, _ in bar_spaces:
            pat = pat.replace('{d}', d)
            vals.append(stat(spaces(G[d], pat, untrained if pat.startswith('untrained') else seeds), pearson))
        ax[0].bar(np.arange(len(bar_spaces)) + (i - 0.5) * 0.4, [v[0] for v in vals], 0.4, yerr=[v[1] for v in vals],
                  color=COLOR[d], capsize=2, label=NAME[d])
        low = min(low, min(v[0] - v[1] for v in vals))
        for pat, idx, ls, mk in ((f'{d}_s{{k}}_L2', seeds, '-', 'o'), ('untrained{k}_L2', untrained, ':', 's')):
            m = [stat(spaces(G[d], pat, idx), ari(k)) for k in ks]
            ax[1].errorbar(ks, [v[0] for v in m], [v[1] for v in m], color=COLOR[d], ls=ls, marker=mk, capsize=2)
            high = max(high, max(v[0] + v[1] for v in m))
    ax[0].set_xticks(range(len(bar_spaces)))
    ax[0].set_xticklabels([label for _, label in bar_spaces])
    ax[0].set_ylabel('distance correlation $r$')
    ax[0].set_title('(a) Pairwise distances')
    ax[0].set_ylim(low, 1)
    ax[0].legend()
    ax[1].set_xscale('log', base=2)
    ax[1].set_xticks(ks)
    ax[1].set_xticklabels(ks)
    ax[1].minorticks_off()
    ax[1].set_xlabel('clusters $k$')
    ax[1].set_ylabel('ARI with belief clusters')
    ax[1].set_title('(b) $k$-means')
    ax[1].set_ylim(-0.1, 1 if high > 0.6 else min(1, high + 0.3))
    ax[1].legend(handles=[Line2D([], [], color=DARK, marker='o', label='trained'),
                          Line2D([], [], color=DARK, ls=':', marker='s', label='untrained')])
    save(cfg, fig, 'fig_geometry')

def fig_spectral(cfg):
    G, seeds = geometry(cfg), cfg['train']['seeds']
    untrained = range(cfg['analysis']['n_untrained'])
    ks = [4, 8, 16]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.3), layout='constrained', sharey=True)
    high = 0.0
    for a, (kind, title) in zip(ax, (('kmeans', '(a) $k$-means'), ('spectral', '(b) Spectral clustering'))):
        for d in PLOT_ORDER:
            for grp, names, ls, mk in (('trained', [f'{d}_s{k}_L2' for k in seeds], '-', 'o'),
                                       ('untrained', [f'untrained{k}_L2' for k in untrained], ':', 's')):
                if kind == 'kmeans':
                    m = np.array([[G[d]['spaces'][n]['kmeans_ari'].get(str(k), np.nan) for k in ks] for n in names])
                else:
                    m = np.array([[G[d]['spectral_ari'][n][str(k)] for k in ks] for n in names])
                a.errorbar(ks, m.mean(0), m.std(0, ddof=1), color=COLOR[d], ls=ls, marker=mk,
                           label=NAME[d] if grp == 'trained' else None)
                high = max(high, float(np.nan_to_num(m).max()))
        a.set_xscale('log', base=2)
        a.set_xticks(ks)
        a.set_xticklabels(ks)
        a.minorticks_off()
        a.set_xlabel('clusters $k$')
        a.set_title(title)
    ax[0].set_ylim(-0.04, min(1.0, high + 0.2))
    ax[0].set_ylabel('ARI with belief clusters')
    ax[0].legend()
    save(cfg, fig, 'fig_spectral')

def fig_regularization(cfg):
    r = read_json(cfg.path('results', 'regularization.json'))
    p = read_json(cfg.path('results', 'prediction.json'))['domains']['real']['scores']
    U = n_units(cfg)
    seeds, weights = r['seeds'], r['weights']
    labels, xs = [f'{w:g}' for w in weights], np.arange(len(weights))
    W, H = r['windows']['models'], r['histories']

    def series(table, getter):
        return [np.array([getter(table[f'{w}|{k}']) for k in seeds]) for w in weights]

    def line(a, values, color, **kw):
        a.errorbar(xs, [v.mean() for v in values], [v.std(ddof=1) for v in values], color=color, **kw)

    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.4), layout='constrained')
    line(ax[0], series(W, lambda d: d['train_anchor_target_spearman']), GREY, marker='s', label='training')
    line(ax[0], series(W, lambda d: d['test']['target_spearman']), DARK, marker='o', label='held-out')
    ax[0].set_title('(a) Target agreement')
    ax[0].set_ylabel('Spearman, 8-bin windows')
    ax[0].set_ylim(0, 1.05)
    ax[0].legend(loc='lower right', handlelength=1.4)

    scores = series(H, lambda d: U * d['test_next_bin_loss'])
    constant = U * p['constant|real']
    line(ax[1], scores, RED, marker='o', label='transformer')
    ax[1].axhline(constant, color=GREY, ls='--', lw=1, label='constant rate')
    for x, v in zip(xs, scores):
        ax[1].annotate(f'{v.mean():.3f}', (x, v.mean()), textcoords='offset points', xytext=(0, 7), ha='center', va='bottom',
                       rotation=90, fontsize=8)
    low = min(min(v.min() for v in scores), constant)
    gain = max(constant - low, 0.1)
    ax[1].set_ylim(low - 0.3 * gain, max(constant, max(v.max() for v in scores)) + 0.12 * gain)
    ax[1].set_xlim(-0.5, len(weights) - 0.5)
    ax[1].set_title('(b) Prediction')
    ax[1].set_ylabel('score per population bin $\\downarrow$')
    ax[1].legend(loc='center', bbox_to_anchor=(0.5, 0.72))

    line(ax[2], series(W, lambda d: 100 * d['test']['top2_variance_train_axes']), DARK, marker='o', label='8-bin windows')
    line(ax[2], series(H, lambda d: 100 * d['top2_variance_train_axes']), RED, marker='s', label='long histories')
    ax[2].set_title('(c) Concentration')
    ax[2].set_ylabel('variance in 2 PCs (%)')
    ax[2].set_ylim(0, 128)
    ax[2].set_yticks(range(0, 101, 20))
    ax[2].legend(loc='upper left', handlelength=1.4)
    for a in ax:
        a.set_xticks(xs)
        a.set_xticklabels(labels)
        a.set_xlabel(r'weight $\lambda$')
    save(cfg, fig, 'fig_regularization')

def fig_trials(cfg):
    d = read_json(cfg.path('results', 'regularization.json'))['trial_differences']
    U = n_units(cfg)
    fig, ax = plt.subplots(1, len(d), figsize=(WIDTH, 2.3), layout='constrained', sharey=True, squeeze=False)
    for a, (lam, v), lab in zip(ax[0], d.items(), 'abcd'):
        x = U * np.sort(np.array(v['per_trial']))
        a.axhline(0, color=INK, lw=0.8)
        a.scatter(np.arange(len(x)), x, s=9, color=RED, linewidths=0)
        a.axhline(U * v['median'], color=DARK, ls='--', lw=1, label='median')
        a.set_title(f'({lab}) $\\lambda={lam}$: {100 * v["fraction_higher"]:.0f}% of trials higher')
        a.set_xlabel('held-out trials, sorted')
        a.legend(loc='upper left')
    ax[0, 0].set_ylabel('score minus $\\lambda=0$\n(per population bin)')
    save(cfg, fig, 'fig_trials')

def fig_hmm_convergence(cfg):
    sel = read_json(cfg.path('hmm', 'selected.json'))
    K = sel['K']
    fits = {(f['K'], f['restart']): read_json(cfg.path('hmm', f"fit_K{f['K']}_r{f['restart']}.json")) for f in sel['fits']}
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.5), layout='constrained')
    for (k, r), d in sorted(fits.items()):
        if k != K:
            continue
        c, mk = (RED, BLUE, GREY, DARK)[r % 4], 'os^D'[r % 4]
        blocks = d['blocks']
        it = [b['iteration'] for b in blocks]
        ax[0].semilogy(it[1:], [max(b['gain'], 1e-12) for b in blocks[1:]], marker=mk, ms=2.4, lw=1, color=c, label=f'restart {r}')
        ax[1].plot(it, [b['val_ll_per_bin'] for b in blocks], marker=mk, ms=2.4, lw=1, color=c)
    ax[0].axhline(cfg['hmm']['tol'], color=INK, ls='--', lw=0.8)
    ax[0].set_title(f'(a) Training gain, $K={K}$')
    ax[0].set_ylabel('nats / bin / iteration')
    ax[0].set_xlabel('EM iteration')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=4)
    ax[1].set_title(f'(b) Validation, $K={K}$')
    ax[1].set_ylabel('log-likelihood (nats/bin)')
    ax[1].set_xlabel('EM iteration')
    Ks = sorted({k for k, _ in fits})
    for i, k in enumerate(Ks):
        v = [d['val_ll_per_bin'] for (kk, _), d in fits.items() if kk == k]
        ax[2].plot([i] * len(v), v, 'o', color=DARK, ms=3.5)
    ax[2].set_xticks(range(len(Ks)))
    ax[2].set_xticklabels(Ks)
    ax[2].set_xlim(-0.5, len(Ks) - 0.5)
    ax[2].set_title('(c) Selection')
    ax[2].set_xlabel('states $K$')
    save(cfg, fig, 'fig_hmm_convergence')

def fig_learning_curves(cfg):
    ref = read_json(cfg.path('results', 'prediction.json'))['validation_references']
    seeds, U = cfg['train']['seeds'], n_units(cfg)
    ref = {d: {k: U * v for k, v in ref[d].items()} for d in ref}
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout='constrained')
    shades = (1.0, 0.65, 0.4)
    for a, d in zip(ax, PLOT_ORDER):
        low, high = ref[d]['hmm'], ref[d]['constant']
        for j, k in enumerate(seeds):
            log = read_json(cfg.path('runs', d, f's{k}', 'log.json'))
            log['best_val'] *= U
            log['history'] = [dict(h, train=U * h['train'], val=U * h['val']) for h in log['history']]
            u = [h['update'] for h in log['history']]
            col = matplotlib.colors.to_rgba(COLOR[d], shades[j % 3])
            a.plot(u, [h['val'] for h in log['history']], color=col, lw=1.1)
            a.plot(u, [h['train'] for h in log['history']], color=col, lw=0.9, ls=':')
            a.plot([log['best_update']], [log['best_val']], 'o', color=col, ms=4.5, mec=INK, mew=0.6)
            low = min(low, log['best_val'], min(h['train'] for h in log['history']))
            tail = [h for h in log['history'] if h['update'] >= 0.25 * log['total_updates']]
            high = max([high] + [h[key] for h in tail for key in ('val', 'train')])
        a.axhline(ref[d]['constant'], color=GREY, ls='--', lw=0.9)
        a.axhline(ref[d]['hmm'], color=INK, ls='-.', lw=0.9)
        gap = max(high - low, 0.1)
        a.set_ylim(low - 0.12 * gap, high + 0.3 * gap)
        a.set_title(NAME[d])
        a.set_xlabel('optimizer updates')
    ax[0].set_ylabel('score per population bin $\\downarrow$')
    handles = [Line2D([], [], color=DARK, label='validation'), Line2D([], [], color=DARK, ls=':', label='training subset'),
               Line2D([], [], color=GREY, ls='--', label='constant (val.)'), Line2D([], [], color=INK, ls='-.', label='HMM (val.)'),
               Line2D([], [], color=DARK, ls='', marker='o', mec=INK, label='checkpoint')]
    fig.legend(handles=handles, loc='outside lower center', ncols=5, handlelength=1.6, columnspacing=0.9)
    save(cfg, fig, 'fig_learning_curves')

FIGURES = ('fig_schematic', 'fig_embeddings', 'fig_embedding_grid', 'fig_geometry', 'fig_pca', 'fig_spectral',
           'fig_regularization', 'fig_trials', 'fig_hmm_convergence', 'fig_learning_curves')

def all_figures(cfg):
    with plt.rc_context(STYLE):
        for name in FIGURES:
            globals()[name](cfg)
    merged = PdfWriter()
    for name in FIGURES:
        merged.append(str(cfg.path('figures', f'{name}.pdf')))
    merged.write(str(cfg.path('figures.pdf')))
