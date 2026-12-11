# %% Cross-correlograms between the units selected by unit_summary_DRN.py.
#
# Selected units = tagged units (TAGGED_CRITERION) + the matched non-tagged selection
# (nontagged_matched_selection.csv, minus units a later 'replacement' row superseded).
# Pairs, within a session only:
#   tagged_nontagged: each non-tagged unit with the tagged unit it was matched to (nearest
#                     neighbour in CCF, distance_um in the selection table)
#   tagged_tagged:    every pair of tagged units
# Correlograms come from {session}_correlogram_laser_{short,long}.pkl (opto_tagging.py), the same
# source as the ACG panels of the unit summaries; laser-free periods only.
#
#     python cross_corr_selected_DRN.py            # reuses pair_cache.pkl if present
#     python cross_corr_selected_DRN.py --refresh  # rebuild pairs and re-read the correlogram pickles

import os
import sys
import itertools
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.append('/root/capsule/code/beh_ephys_analysis')
import unit_summary_DRN as usd

DATA_TYPE = 'raw'
OUT = os.path.join(usd.OUT_DIR, 'cross_corr_selected')
COLS, ROWS = 4, 3  # pairs per page = COLS (each pair: short + long panel)
TAGGED_C, NONTAG_C = usd.TAGGED_UNIT, usd.NONTAGGED_POP


def selected_pairs():
    tagged = usd.tagged_ccf().rename(columns={'unit': 'unit_id'})
    tagged = tagged[['session', 'unit_id'] + usd.CCF_COLS]
    sel = pd.read_csv(usd.NONTAGGED_SELECTION)
    sel = sel[~sel.set_index(['session', 'unit_id']).index.isin(
        sel.dropna(subset=['replaces_unit']).assign(unit_id=lambda d: d['replaces_unit'].astype(int))
        .set_index(['session', 'unit_id']).index)]
    rows = []
    for r in sel.itertuples():
        rows.append(dict(kind='tagged_nontagged', session=r.session, unit_1=r.matched_tagged_unit,
                         unit_2=r.unit_id, distance_um=r.distance_um))
    for session, g in tagged.groupby('session'):
        for a, b in itertools.combinations(g.itertuples(), 2):
            d = 1000 * np.linalg.norm(np.array([getattr(a, c) for c in usd.CCF_COLS])
                                      - np.array([getattr(b, c) for c in usd.CCF_COLS]))
            rows.append(dict(kind='tagged_tagged', session=session, unit_1=a.unit_id,
                             unit_2=b.unit_id, distance_um=round(d, 1)))
    return pd.DataFrame(rows)


def load_ccg(session):
    """{'short'|'long': pickle} of laser-free/laser correlogram matrices written by opto_tagging.py."""
    d = usd.session_dirs(session)[f'opto_dir_{DATA_TYPE}']
    out = {}
    for k in ['short', 'long']:
        f = os.path.join(d, f'{session}_correlogram_laser_{k}.pkl')
        out[k] = usd._load_pickle(f)
    return out if all(v is not None for v in out.values()) else None


def pair_ccg(cc, u1, u2, kind):
    """Laser-free counts of unit_2 spikes at lag t relative to unit_1 spikes (matrix [i, j]),
    normalized to a fraction of the pair's counts; None if either unit is missing."""
    c = cc[kind]
    ids = np.asarray(c['unit_ids_nolaser'])
    if u1 not in ids or u2 not in ids:
        return None
    i, j = np.where(ids == u1)[0][0], np.where(ids == u2)[0][0]
    v = c['correlogram_nolaser'][i, j, :].astype(float)
    bins = np.asarray(c['time_bins'])
    return 0.5 * (bins[1:] + bins[:-1]), (v / v.sum() if v.sum() > 0 else v), int(v.sum())


def plot_pair(axs, ccs, r):
    c = TAGGED_C if r.kind == 'tagged_tagged' else NONTAG_C
    for ax, kind in zip(axs, ['short', 'long']):
        lags, v, _ = ccs[kind]
        ax.axhline(1 / len(v), color='k', lw=0.6, ls='--')  # flat (uncorrelated) level
        w = np.diff(lags).mean()
        ax.stairs(v, np.append(lags - w / 2, lags[-1] + w / 2), color=c, fill=True)  # one patch, not 100 bars
        ax.axvline(0, color='k', lw=0.4, ls=':')
        ax.tick_params(labelsize=7)
        usd.style(ax)
        ax.set_xlabel('lag (ms)', fontsize=7)
    axs[0].set_title(f'{r.session[-19:-9]} {r.unit_1}(tag)-{r.unit_2}'
                     f'{"(tag)" if r.kind == "tagged_tagged" else ""}  {r.distance_um:.0f} um  n={ccs["long"][2]}', fontsize=7)


def peak_stats(ccs):
    """Peak within |lag| <= 5 ms, z-scored against the 20-50 ms flanks (short window)."""
    lags, v, _ = ccs['short']
    near, flank = np.abs(lags) <= 5, np.abs(lags) >= 20
    sd = v[flank].std()
    return (v[near].max() - v[flank].mean()) / sd if sd > 0 else np.nan


def build_cache():
    """Pairs table + {(session, unit_1, unit_2): {'short': (lags, v), 'long': (lags, v)}} for the
    selected pairs. Each session's (large, slow to read) correlogram pickles are loaded once."""
    pairs = selected_pairs()
    data = {}
    for session, g in pairs.groupby('session'):
        cc = load_ccg(session)
        print(f'loaded {session} ({len(g)} pairs)', flush=True)
        for r in g.itertuples():
            ccs = None if cc is None else {k: pair_ccg(cc, r.unit_1, r.unit_2, k) for k in ['short', 'long']}
            if ccs is not None and all(v is not None for v in ccs.values()):
                data[(session, r.unit_1, r.unit_2)] = ccs
    return {'pairs': pairs, 'data': data}


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    cache_file = os.path.join(OUT, 'pair_cache.pkl')
    if '--refresh' in sys.argv or not os.path.exists(cache_file):
        cache = build_cache()
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f)
    else:
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
    pairs, out_rows = cache['pairs'], []
    for kind, g in pairs.groupby('kind'):
        # order by session date (then session name), then unit numbers; distance is only reported
        g = g.assign(date=g['session'].str[-19:-9]).sort_values(['date', 'session', 'unit_1', 'unit_2'])
        g = g.drop(columns='date')
        items = []
        for r in g.itertuples():
            ccs = cache['data'].get((r.session, r.unit_1, r.unit_2))
            if ccs is None:
                out_rows.append({**r._asdict(), 'found': False})
                continue
            out_rows.append({**r._asdict(), 'found': True, 'peak_z': peak_stats(ccs), 'n_pair_spikes_long': ccs['long'][2]})
            items.append((r, ccs))
        with PdfPages(os.path.join(OUT, f'cross_corr_{kind}.pdf')) as pdf:
            for i in range(0, len(items), COLS * ROWS // 2):
                chunk = items[i:i + COLS * ROWS // 2]
                fig, axes = plt.subplots(ROWS, COLS, figsize=(16, 9))
                axes = axes.reshape(-1)
                for ax in axes:
                    ax.set_visible(False)
                for k, (r, cc) in enumerate(chunk):
                    pair_axes = axes[2 * k:2 * k + 2]
                    for ax in pair_axes:
                        ax.set_visible(True)
                    plot_pair(pair_axes, cc, r)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        print(f'{kind}: {len(items)} of {len(g)} pairs plotted')
    res = pd.DataFrame(out_rows).drop(columns='Index', errors='ignore')
    res.to_csv(os.path.join(OUT, 'selected_pairs.csv'), index=False)
    print('missing pairs by session:')
    print(res[~res['found']].groupby('session').size())
