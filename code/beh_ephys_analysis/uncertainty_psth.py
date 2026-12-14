"""Average PSTHs around the uncertainty windows, split by terciles of EU or UU (cf. Grossman et al. 2021).

For each window (utils/uncertainty_windows.py) the units whose rate in that window is significantly
correlated with the window's variable (unit_window_corr.csv from uncertainty_spike_table.py; p < --alpha)
are selected and split by sign of rho. Per unit, trials are split into terciles of the window's variable
(EU or UU; ranks within the unit's valid trials, so ties cannot empty a tercile), the PSTH of each tercile
is computed around the window's event, normalized per unit, then averaged across units (mean +/- SEM).

Trials are used only if the whole PSTH range lies inside the unit's stable period and the window's
variable and event exist (no-response trials have no first lick, UU is NaN there).
PSTHs use the same causal PSP kernel as the unit summaries, so they lag the raw counts used for the
correlation / terciles by roughly the kernel's width; the shaded band marks the counting window.

Outputs (OUT_DIR): uncertainty_psth_terciles.pdf, uncertainty_psth_terciles.pkl (per-unit tercile PSTHs,
selection and settings, so figures can be redrawn without recomputing).

    python uncertainty_psth.py
    python uncertainty_psth.py --alpha 0.01 --norm hz --pad 2 --window fast_EU=go_cue,0,0.3,EU
    python uncertainty_psth.py --replot            # redraw from the pickle
Note: window overrides must match those used for uncertainty_spike_table.py (default: its windows.json).
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unit_summary_DRN as usd
import uncertainty_spike_table as ust
from utils.beh_functions import get_unit_tbl
from utils.uncertainty_windows import load_windows

OUT_DIR = ust.OUT_DIR
TERCILE_COLORS = ['#9ecae1', '#4292c6', '#08306b']  # low -> high
TERCILE_LABELS = ['low', 'mid', 'high']


def terciles(values):
    """0/1/2 label per value by rank (NaN -> -1); ties broken by order so each group is ~n/3."""
    lab = np.full(len(values), -1)
    ok = np.isfinite(values)
    ranks = pd.Series(values[ok]).rank(method='first').values - 1
    lab[ok] = np.floor(3 * ranks / ok.sum()).astype(int)
    return lab


def normalize(psth, mode, all_trials_mat):
    """psth: (3, T). 'zscore' uses the unit's mean/SD over all trials x bins, 'hz' leaves Hz."""
    if mode == 'hz':
        return psth
    mu, sd = np.nanmean(all_trials_mat), np.nanstd(all_trials_mat)
    return (psth - mu) / sd if sd > 0 else psth * np.nan


def session_unit_psths(session, selected, windows, tbl, pad, step, norm):
    """selected: DataFrame (unit_id, window, rho). Returns list of result dicts."""
    unc = tbl[tbl['session'] == session]
    first = unc[unc['unit_id'] == unc['unit_id'].iloc[0]]
    events = ust.session_events(session, first.reset_index(drop=True).rename(columns={'go_cue': 'goCue_start_time'}))
    unit_tbl = get_unit_tbl(session, ust.DATA_TYPE, summary=False)
    out = []
    for r in selected.itertuples():
        spec = windows[r.window]
        tb, tf = spec.t0 - pad, spec.t1 + pad
        spikes = unit_tbl.loc[unit_tbl['unit_id'] == r.unit_id, 'spike_times'].values[0]
        cut = ust.unit_cut(session, r.unit_id)
        g = unc[unc['unit_id'] == r.unit_id].reset_index(drop=True)
        ev = events[spec.event]
        ok = np.isfinite(ev) & np.isfinite(g[spec.var].values) & np.isfinite(g[f'rate_{r.window}'].values)
        if cut[0] is not None:
            ok &= ev + tb >= cut[0]
        if cut[1] is not None:
            ok &= ev + tf <= cut[1]
        if ok.sum() < 30:
            continue
        lab = terciles(np.where(ok, g[spec.var].values, np.nan))
        mat, t = usd.causal_kernel_matrix(spikes, ev[ok], tb, tf, step)
        lab_ok = lab[ok]
        psth = np.vstack([mat[lab_ok == k].mean(0) for k in range(3)])
        out.append(dict(session=session, unit_id=r.unit_id, window=r.window, rho=r.rho, p=r.p, time=t,
                        psth_hz=psth, psth=normalize(psth, norm, mat), n_trials=[int((lab_ok == k).sum()) for k in range(3)],
                        var_mean=[float(g[spec.var].values[ok][lab_ok == k].mean()) for k in range(3)]))
    return out


def plot(results, windows, args, path):
    names = list(windows)
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 3.1 * len(names)), squeeze=False, sharex='row')
    for i, name in enumerate(names):
        spec = windows[name]
        for j, (sign, title) in enumerate([(1, 'rate increases with'), (-1, 'rate decreases with')]):
            ax = axes[i, j]
            rs = [r for r in results if r['window'] == name and np.sign(r['rho']) == sign]
            for k in range(3):
                if not rs:
                    break
                m = np.vstack([r['psth'][k] for r in rs])
                mean, sem = np.nanmean(m, 0), np.nanstd(m, 0) / np.sqrt(len(rs))
                ax.plot(rs[0]['time'], mean, color=TERCILE_COLORS[k], label=f'{TERCILE_LABELS[k]} {spec.var}')
                ax.fill_between(rs[0]['time'], mean - sem, mean + sem, color=TERCILE_COLORS[k], alpha=0.25, lw=0)
            ax.axvspan(spec.t0, spec.t1, color='0.85', zorder=0)
            ax.axvline(0, color='0.4', lw=0.8, ls=':')
            ax.set_title(f'{name}: {title} {spec.var} (n={len(rs)} units)', fontsize=9)
            ax.set_xlabel(f'Time from {spec.event.replace("_", " ")} (s)')
            ax.set_ylabel('Firing rate (z)' if args.norm == 'zscore' else 'Firing rate (Hz)')
            if j == 0 and rs:
                ax.legend(frameon=False, fontsize=7)
            for s in ['top', 'right']:
                ax.spines[s].set_visible(False)
    fig.suptitle(f'Units with p < {args.alpha} (rate in window vs {", ".join(sorted({w.var for w in windows.values()}))}); '
                 f'terciles within unit', fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows-json', help='default: windows.json written by uncertainty_spike_table.py')
    ap.add_argument('--window', action='append', default=[], metavar='NAME=EVENT,T0,T1,VAR')
    ap.add_argument('--alpha', type=float, default=0.05, help='unit selection: correlation p < alpha')
    ap.add_argument('--pad', type=float, default=1.0, help='seconds of PSTH on each side of the window')
    ap.add_argument('--step', type=float, default=0.02, help='PSTH bin step (s)')
    ap.add_argument('--norm', choices=['zscore', 'hz'], default='zscore')
    ap.add_argument('--in-dir', default=OUT_DIR)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--replot', action='store_true')
    args = ap.parse_args()

    pkl = os.path.join(args.out_dir, 'uncertainty_psth_terciles.pkl')
    if args.replot:
        with open(pkl, 'rb') as f:
            saved = pickle.load(f)
        results, windows = saved['results'], saved['windows']
    else:
        windows = load_windows(args.windows_json or os.path.join(args.in_dir, 'windows.json'), args.window)
        tbl = pd.read_csv(os.path.join(args.in_dir, 'unit_trial_uncertainty_rates.csv'))
        corr = pd.read_csv(os.path.join(args.in_dir, 'unit_window_corr.csv'))
        corr = corr[(corr['p'] < args.alpha) & corr['window'].isin(windows)]
        results = []
        for session, sel in corr.groupby('session'):
            try:
                results += session_unit_psths(session, sel, windows, tbl, args.pad, args.step, args.norm)
            except Exception as e:
                print(f'{session}: FAILED {type(e).__name__}: {e}')
            print(f'{session}: {len(sel)} selected unit-windows')
        with open(pkl, 'wb') as f:
            pickle.dump(dict(results=results, windows=windows, args=vars(args)), f)
    os.makedirs(args.out_dir, exist_ok=True)
    plot(results, windows, args, os.path.join(args.out_dir, 'uncertainty_psth_terciles.pdf'))
    summ = pd.DataFrame([dict(window=r['window'], sign=np.sign(r['rho'])) for r in results])
    print(summ.value_counts().sort_index().to_string())


if __name__ == '__main__':
    main()
