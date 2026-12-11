# %% Cross-correlograms of the selected pairs with the post-go-cue period removed.
#
# Control for shared go-cue responses: spikes of BOTH units falling in [go cue, go cue + EXCL_S] are
# dropped before the correlogram is computed, so stimulus-locked co-modulation cannot produce peaks.
# Same pairs, ordering, bins and behaviour-period restriction as cross_corr_selected_DRN.py (the
# precomputed pickles' 'nolaser' = spikes between the pre and post opto-tagging blocks). Correlograms are
# recomputed from the unit table's spike times; with --check the no-exclusion recomputation is compared
# with the pickles. Each panel overlays the unexcluded correlogram (grey) on the excluded one (colour).
#
#     python cross_corr_selected_gocue_excl_DRN.py [--excl 0.25] [--check]

import os
import sys
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.append('/root/capsule/code/beh_ephys_analysis')
sys.path.append('/root/capsule/code/beh_ephys_analysis/utils')
import unit_summary_DRN as usd
import cross_corr_selected_DRN as ccs_mod
from beh_functions import get_session_tbl

EXCL_S = float(sys.argv[sys.argv.index('--excl') + 1]) if '--excl' in sys.argv else 0.25
OUT = os.path.join(ccs_mod.OUT, f'go_excluded_{int(round(EXCL_S * 1000))}ms')
COLS, ROWS = ccs_mod.COLS, ccs_mod.ROWS


def behavior_period(session):
    """(start, end) of the behaviour period in spike-time clock, as defined in session_crosscorr."""
    d = usd.session_dirs(session)[f'opto_dir_{ccs_mod.DATA_TYPE}']
    o = pd.read_csv(os.path.join(d, f'{session}_opto_session.csv'))
    pre, post = o.loc[o.pre_post == 'pre', 'time'], o.loc[o.pre_post == 'post', 'time']
    if o.pre_post.nunique() == 1:
        return -np.inf, o['time'].min()
    return pre.max(), post.min()


def drop_windows(t, starts, excl):
    """Spike times t (sorted) outside every [start, start + excl] window."""
    if len(starts) == 0:
        return t
    i = np.searchsorted(starts, t, side='right') - 1  # last go cue at or before each spike
    inside = (i >= 0) & (t - starts[np.clip(i, 0, None)] <= excl)
    return t[~inside]


def ccg(t1, t2, edges):
    """Counts of t2 spikes in lag bins `edges` (s) relative to each t1 spike."""
    out = np.zeros(len(edges) - 1)
    for k in range(0, len(t1), 20000):
        c = np.searchsorted(t2, t1[k:k + 20000, None] + edges[None, :]).sum(axis=0)
        out += np.diff(c)
    return out


def norm(v):
    return v / v.sum() if v.sum() > 0 else v


def compute_session(session, g, bins, check_cc=None):
    unit_tbl = usd.get_unit_tbl(session, ccs_mod.DATA_TYPE, summary=False).set_index('unit_id')
    go = np.sort(get_session_tbl(session)['goCue_start_time'].values)
    lo, hi = behavior_period(session)
    cache, res = {}, {}

    def spikes(u, excl):
        if (u, excl) not in cache:
            t = np.sort(np.asarray(unit_tbl.loc[u, 'spike_times'], float))
            t = t[(t > lo) & (t < hi)]
            cache[(u, excl)] = drop_windows(t, go, excl) if excl else t
        return cache[(u, excl)]

    for r in g.itertuples():
        if r.unit_1 not in unit_tbl.index or r.unit_2 not in unit_tbl.index:
            continue
        out = {}
        for kind in ['short', 'long']:
            edges = bins[kind] / 1000.0  # pickles' bins are in ms
            full = ccg(spikes(r.unit_2, 0), spikes(r.unit_1, 0), edges)  # pickle convention: unit_1 relative to unit_2
            exc = ccg(spikes(r.unit_2, EXCL_S), spikes(r.unit_1, EXCL_S), edges)
            lags = 0.5 * (bins[kind][1:] + bins[kind][:-1])
            out[kind] = dict(lags=lags, full=full, excl=exc)
        res[(session, r.unit_1, r.unit_2)] = out
    return res


def peak_z(lags, v):
    near, flank = np.abs(lags) <= 5, np.abs(lags) >= 20
    sd = v[flank].std()
    return (v[near].max() - v[flank].mean()) / sd if sd > 0 else np.nan


def plot_pair(axs, d, r):
    c = ccs_mod.TAGGED_C if r.kind == 'tagged_tagged' else ccs_mod.NONTAG_C
    for ax, kind in zip(axs, ['short', 'long']):
        lags = d[kind]['lags']
        w = np.diff(lags).mean()
        e = np.append(lags - w / 2, lags[-1] + w / 2)
        full, exc = norm(d[kind]['full']), norm(d[kind]['excl'])
        ax.axhline(1 / len(lags), color='k', lw=0.6, ls='--')
        ax.stairs(exc, e, color=c, fill=True, alpha=0.6)
        ax.stairs(full, e, color='0.3', lw=0.8)
        ax.axvline(0, color='k', lw=0.4, ls=':')
        ax.tick_params(labelsize=7)
        usd.style(ax)
        ax.set_xlabel('lag (ms)', fontsize=7)
    n_full, n_exc = int(d['long']['full'].sum()), int(d['long']['excl'].sum())
    axs[0].set_title(f'{r.session[-19:-9]} {r.unit_1}(tag)-{r.unit_2}'
                     f'{"(tag)" if r.kind == "tagged_tagged" else ""}  {r.distance_um:.0f} um  '
                     f'n={n_exc}/{n_full}', fontsize=7)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    cache_file = os.path.join(OUT, 'pair_cache.pkl')
    pairs = ccs_mod.selected_pairs()
    if '--refresh' in sys.argv or not os.path.exists(cache_file):
        data = {}
        for session, g in pairs.groupby('session'):
            cc = ccs_mod.load_ccg(session)
            if cc is None:
                print('no correlogram pickle', session)
                continue
            bins = {k: np.asarray(cc[k]['time_bins']) for k in ['short', 'long']}
            data.update(compute_session(session, g, bins))
            print(f'computed {session} ({len(g)} pairs)', flush=True)
            if '--check' in sys.argv:  # recomputation vs. pickle (no exclusion) -- orientation
                for r in g.head(5).itertuples():
                    p = ccs_mod.pair_ccg(cc, r.unit_1, r.unit_2, 'short')
                    d = data.get((session, r.unit_1, r.unit_2))
                    if p is None or d is None:
                        continue
                    mine = norm(d['short']['full'])
                    print(f'  check {r.unit_1}-{r.unit_2}: max|diff| {np.abs(mine - p[1]).max():.4f}, '
                          f'flipped {np.abs(mine[::-1] - p[1]).max():.4f}')
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
    else:
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)

    out_rows = []
    for kind, g in pairs.groupby('kind'):
        g = g.assign(date=g['session'].str[-19:-9]).sort_values(['date', 'session', 'unit_1', 'unit_2']).drop(columns='date')
        items = []
        for r in g.itertuples():
            d = data.get((r.session, r.unit_1, r.unit_2))
            if d is None:
                out_rows.append({**r._asdict(), 'found': False})
                continue
            lags = d['short']['lags']
            out_rows.append({**r._asdict(), 'found': True,
                             'peak_z_full': peak_z(lags, norm(d['short']['full'])),
                             'peak_z_excl': peak_z(lags, norm(d['short']['excl'])),
                             'n_long_full': int(d['long']['full'].sum()),
                             'n_long_excl': int(d['long']['excl'].sum())})
            items.append((r, d))
        per = COLS * ROWS // 2
        with PdfPages(os.path.join(OUT, f'cross_corr_{kind}_go_excluded.pdf')) as pdf:
            for i in range(0, len(items), per):
                fig, axes = plt.subplots(ROWS, COLS, figsize=(16, 9))
                axes = axes.reshape(-1)
                for ax in axes:
                    ax.set_visible(False)
                for k, (r, d) in enumerate(items[i:i + per]):
                    pa = axes[2 * k:2 * k + 2]
                    for ax in pa:
                        ax.set_visible(True)
                    plot_pair(pa, d, r)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        print(f'{kind}: {len(items)} of {len(g)} pairs plotted')
    res = pd.DataFrame(out_rows).drop(columns='Index', errors='ignore')
    res.to_csv(os.path.join(OUT, 'selected_pairs_go_excluded.csv'), index=False)
    ok = res[res['found']]
    print(ok.groupby('kind')[['peak_z_full', 'peak_z_excl']].describe().T.to_string())
