"""Where do the uncertainty-correlated DRN units sit? Six categories = 3 windows x (rate increases /
decreases with the window's variable), from unit_window_corr.csv (uncertainty_spike_table.py).

Figure: one row per category, three planes as in cs_population_DRN.ipynb (ML-AP, ML-DV, AP-DV, DR + wing
meshes), the category's units in colour over all other tested tagged units in gray. A unit can belong to
several categories (e.g. fast_EU and slow_EU), so categories are not exclusive.

Stats (uncertainty_anatomy_stats.csv): per category and axis, the mean coordinate of the category minus
that of the other tested units, with a permutation p-value. Labels are permuted WITHIN session after
removing each session's mean coordinate, so the test asks about variation inside an insertion and cannot
be driven by one animal/insertion having more units of a category. The same test is run for
increase-vs-decrease within each window. Also reported: the unit-level Mann-Whitney p ('p_mwu'), which
treats units as independent and is optimistic since units from one insertion are correlated; a
sessions-level summary is given by n_sessions. 6 categories x 3 axes (+ 3 x 3) tests: p values are not
corrected for multiple comparisons.

    python uncertainty_anatomy.py
    python uncertainty_anatomy.py --alpha 0.01 --n-perm 20000
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import cs_population_DRN as cp
import uncertainty_spike_table as ust

WINDOW_COLORS = {'fast_EU': '#2a6fb0', 'fast_UU': '#d6402a', 'slow_EU': '#2e9e6b'}
EXTRA_COLORS = ['#8a5ab0', '#c98a1b', '#3a3a3a']
SIGN_MARKER = {1: '^', -1: 'v'}
SIGN_NAME = {1: 'increases', -1: 'decreases'}
AXES = ['ML', 'AP', 'DV']


def build_units(alpha, windows):
    corr = pd.read_csv(os.path.join(ust.OUT_DIR, 'unit_window_corr.csv'))
    corr = corr[corr['window'].isin(windows)]
    master = cp.master_units()
    units = master[master['tagged'] & master['has_ccf']].copy()
    tested = corr[['session', 'unit_id']].drop_duplicates()
    units = units.merge(tested, on=['session', 'unit_id'])  # tagged units that were analyzed
    for w in windows:
        c = corr[corr['window'] == w].set_index(['session', 'unit_id'])
        key = pd.MultiIndex.from_frame(units[['session', 'unit_id']])
        rho, p = c['rho'].reindex(key).values, c['p'].reindex(key).values
        for s, name in SIGN_NAME.items():
            units[f'{w}|{name}'] = (p < alpha) & (np.sign(rho) == s)
    return units


def categories(windows):
    return [(w, s, f'{w}|{SIGN_NAME[s]}') for w in windows for s in (1, -1)]


def perm_test(units, mask_a, mask_b, axis, n_perm, rng):
    """mean(axis | a) - mean(axis | b), permuting a/b labels within session on session-centred values.
    Units outside a and b are dropped."""
    d = units[mask_a | mask_b]
    x = d[axis].to_numpy(float)
    lab = mask_a[d.index].to_numpy() if hasattr(mask_a, 'index') else mask_a[mask_a | mask_b]
    sess = d['session'].to_numpy()
    xc = x - pd.Series(x).groupby(sess).transform('mean').to_numpy()
    groups = [np.where(sess == s)[0] for s in np.unique(sess)]
    obs = xc[lab].mean() - xc[~lab].mean() if lab.any() and (~lab).any() else np.nan
    raw = x[lab].mean() - x[~lab].mean() if lab.any() and (~lab).any() else np.nan
    if np.isnan(obs):
        return raw, np.nan, np.nan
    null = np.empty(n_perm)
    for i in range(n_perm):
        l2 = lab.copy()
        for g in groups:
            l2[g] = rng.permutation(lab[g])
        null[i] = xc[l2].mean() - xc[~l2].mean()
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1)
    mwu = mannwhitneyu(x[lab], x[~lab]).pvalue
    return raw, p, mwu


def stats_table(units, windows, n_perm, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for w, s, col in categories(windows):
        a, b = units[col], ~units[col]
        for ax in AXES:
            diff, p, pm = perm_test(units, a, b, ax, n_perm, rng)
            rows.append(dict(test='category vs other tested units', window=w, category=SIGN_NAME[s], axis=ax,
                             n_a=int(a.sum()), n_b=int(b.sum()), n_sessions_a=units.loc[a, 'session'].nunique(),
                             diff_mm=diff, p_perm_within_session=p, p_mwu=pm))
    for w in windows:
        a, b = units[f'{w}|increases'], units[f'{w}|decreases']
        for ax in AXES:
            diff, p, pm = perm_test(units, a, b, ax, n_perm, rng)
            rows.append(dict(test='increases vs decreases', window=w, category='inc - dec', axis=ax,
                             n_a=int(a.sum()), n_b=int(b.sum()), n_sessions_a=units.loc[a, 'session'].nunique(),
                             diff_mm=diff, p_perm_within_session=p, p_mwu=pm))
    return pd.DataFrame(rows)


def plot_planes(units, windows, meshes=('DR', 'wing'), pad=0.25, panel=5.0):
    meshes = list(meshes)
    verts, aq = cp._plane_background(meshes, ('DR', 'wing'))
    cats = categories(windows)
    fig, axes = plt.subplots(len(cats), 3, figsize=(3.3 * panel, panel * len(cats) * 0.95), squeeze=False)
    colors = dict(WINDOW_COLORS)
    for w, extra in zip([w for w in windows if w not in colors], EXTRA_COLORS):
        colors[w] = extra
    for r, (w, s, col) in enumerate(cats):
        u, rest = units[units[col]], units[~units[col]]
        for c, (title, xd, yd) in enumerate(cp.PLANES):
            ax = axes[r, c]
            cp._draw_plane(ax, verts, aq, meshes, ('DR', 'wing'), xd, yd)
            ax.scatter(rest[AXES[xd]], rest[AXES[yd]], s=6, color='#b9b7b0', alpha=0.6, lw=0, zorder=2)
            ax.scatter(u[AXES[xd]], u[AXES[yd]], s=30, color=colors[w], marker=SIGN_MARKER[s],
                       edgecolor='white', lw=0.3, zorder=3)
            head = f'{w}: rate {SIGN_NAME[s]} with variable, n={len(u)} of {len(units)} tested\n'
            cp._finish_plane(ax, verts, meshes, units, head + title if c == 0 else title, xd, yd, pad)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--n-perm', type=int, default=10000)
    ap.add_argument('--out-dir', default=ust.OUT_DIR)
    args = ap.parse_args()
    from utils.uncertainty_windows import load_windows
    windows = list(load_windows(os.path.join(ust.OUT_DIR, 'windows.json')))
    units = build_units(args.alpha, windows).reset_index(drop=True)
    print(f'{len(units)} tagged units with CCF and window tests, in {units.session.nunique()} sessions')
    print(units[[c for _, _, c in categories(windows)]].sum().to_string())
    fig = plot_planes(units, windows)
    fig.savefig(os.path.join(args.out_dir, 'uncertainty_anatomy_planes.pdf'))
    st = stats_table(units, windows, args.n_perm)
    st.to_csv(os.path.join(args.out_dir, 'uncertainty_anatomy_stats.csv'), index=False)
    units.to_csv(os.path.join(args.out_dir, 'uncertainty_anatomy_units.csv'), index=False)
    print(st.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
