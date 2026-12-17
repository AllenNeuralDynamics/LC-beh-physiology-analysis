"""Correlate tagged-unit spike rate with video motion energy, per session.

Modeled on pupil_analysis.plot_unit_pupil_correlation, but vectorized (FFT cross-correlation,
cumulative-sum binning) because motion energy is 500 Hz x ~1.5 h x 4 cameras.

For each tagged unit x camera:
  * bin spikes (Hz) and log10(motion energy) into `bin_size` bins over the unit's valid window
    (session ephys_cut ∩ unit drift cut ∩ camera coverage)
  * remove a linear trend from both
  * 'spont' condition: NaN every bin overlapping a trial window ([goCue-0.01, goCue+3.5]);
    'all' condition keeps them
  * Pearson r at lags -max_lag..+max_lag  (positive lag = motion energy LATER than spikes, i.e. spikes lead)
  * null: circularly shift the motion trace by random offsets (>= min_shift s), recompute r(lag);
    p-values for r at lag 0 and for the peak |r| across all lags

Outputs (in <processed_dir>/motion_energy/):
  <session>_me_unit_corr.csv   one row per unit x camera x condition
  <session>_me_xcorr.pkl       full lag curves (dict keyed by (unit_id, camera, condition))
  <session>_me_corr.pdf        per-camera r(lag) heatmaps + lag-0 r vs null

Usage:  python motion_energy_analysis.py behavior_835444_2026-02-20_12-12-35 [--bin 0.5]
"""
import os
import sys
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append('/root/capsule/code/beh_ephys_analysis')
from utils.beh_functions import session_dirs, get_unit_tbl, get_session_tbl
from utils.ephys_functions import load_drift, correlate_nan_bi_fft
from utils.motion_energy_utils import (CAMERAS, load_motion_energy, bin_mean, bin_spike_rate,
                                       trial_overlap_mask, detrend_linear, select_units_by_criteria)


def _xcorr_with_null(spk, me, max_lag, n_shuf, min_shift_bins, rng):
    """r(lag) for spk vs me, plus null r(lag) from circularly shifted me. spk/me may contain NaN."""
    r, lags = correlate_nan_bi_fft(spk, me, max_lag)
    n = len(me)
    null = np.full((n_shuf, len(lags)), np.nan)
    if n > 2 * min_shift_bins + 1:
        for s in range(n_shuf):
            k = rng.integers(min_shift_bins, n - min_shift_bins)
            null[s] = correlate_nan_bi_fft(spk, np.roll(me, k), max_lag)[0]
    return r, lags, null


def _summarize(r, lags, null):
    i0 = int(np.where(lags == 0)[0][0])
    ipk = int(np.nanargmax(np.abs(r))) if np.isfinite(r).any() else i0
    out = {'r0': r[i0], 'peak_r': r[ipk], 'peak_lag_bins': int(lags[ipk])}
    ok = np.isfinite(null).all(axis=1)
    if ok.sum() >= 10:
        # two-sided empirical p with +1 correction
        out['p0'] = (1 + np.sum(np.abs(null[ok, i0]) >= abs(r[i0]))) / (1 + ok.sum())
        peak_null = np.nanmax(np.abs(null[ok]), axis=1)   # max over lags -> accounts for the lag search
        out['p_peak'] = (1 + np.sum(peak_null >= abs(r[ipk]))) / (1 + ok.sum())
        out['null_r0_sd'] = np.nanstd(null[ok, i0])
    else:
        out.update({'p0': np.nan, 'p_peak': np.nan, 'null_r0_sd': np.nan})
    return out


def motion_energy_unit_correlation(session, cameras=CAMERAS, bin_size=0.5, max_lag_s=10.0,
                                   n_shuf=200, min_shift_s=60.0, data_type='curated',
                                   tagged_only=True, trial_window=(-0.01, 3.5), seed=0, plot=True, criteria=None):
    rng = np.random.default_rng(seed)
    sdir = session_dirs(session)
    unit_tbl = get_unit_tbl(session, data_type)
    if unit_tbl is None:
        # fall back to the raw-sorting table (some sessions only have it)
        data_type = 'raw'
        unit_tbl = get_unit_tbl(session, data_type)
    if unit_tbl is None:
        print(f'{session}: no unit table')
        return None
    if tagged_only and 'opto_pass' in unit_tbl.columns:
        unit_tbl = unit_tbl[unit_tbl['opto_pass']]
    if criteria is not None:
        # restrict to units passing a session_combine/metrics/<criteria>.json (e.g. 'waveform_low_DRN')
        keep = select_units_by_criteria(criteria)
        keep = set(keep.loc[keep['session'] == session, 'unit_id'])
        unit_tbl = unit_tbl[unit_tbl['unit_id'].isin(keep)]
    if len(unit_tbl) == 0:
        print(f'{session}: no units after selection')
        return None
    print(f'{session}: {len(unit_tbl)} units from {data_type} table')

    go_cues = get_session_tbl(session)['goCue_start_time'].values
    with open(os.path.join(sdir['processed_dir'], f'{session}_qm.json')) as f:
        rec_start, rec_end = json.load(f)['ephys_cut']

    max_lag = int(round(max_lag_s / bin_size))
    min_shift_bins = int(round(min_shift_s / bin_size))

    rows, curves = [], {}
    for cam in cameras:
        me = load_motion_energy(session, cam)
        if me is None:
            continue
        # per-camera valid window; log10 because ME is heavy-tailed (rare large movements dominate Pearson r)
        t_lo, t_hi = max(rec_start, me['times'][0]), min(rec_end, me['times'][-1])
        # exact zeros occur (identical consecutive frames) -> floor at 0.1% of the camera median so log10 stays finite
        log_me = np.log10(np.maximum(me['me'], 1e-3 * np.median(me['me'])))
        for _, row in unit_tbl.iterrows():
            start, end = t_lo, t_hi
            drift = load_drift(session, row['unit_id'], data_type)
            if drift is not None and 'ephys_cut' in drift:
                if drift['ephys_cut'][0] is not None:
                    start = max(start, drift['ephys_cut'][0])
                if drift['ephys_cut'][1] is not None:
                    end = min(end, drift['ephys_cut'][1])
            if end - start < 20 * bin_size + 2 * min_shift_s:
                continue
            edges = np.arange(start, end, bin_size)
            tc = edges[:-1] + bin_size / 2
            spk = bin_spike_rate(np.asarray(row['spike_times']), edges)
            y = bin_mean(me['times'], log_me, edges)
            in_trial = trial_overlap_mask(edges, go_cues, *trial_window)
            for cond in ('all', 'spont'):
                s, m = spk.copy(), y.copy()
                if cond == 'spont':
                    s[in_trial] = np.nan
                    m[in_trial] = np.nan
                s, m = detrend_linear(s, tc), detrend_linear(m, tc)
                if np.isfinite(s).sum() < 100 or np.isfinite(m).sum() < 100:
                    continue
                r, lags, null = _xcorr_with_null(s, m, max_lag, n_shuf, min_shift_bins, rng)
                summ = _summarize(r, lags, null)
                rows.append({'session': session, 'unit_id': row['unit_id'], 'camera': cam, 'condition': cond,
                             'bin_size': bin_size, 'n_bins_valid': int(np.sum(np.isfinite(s) & np.isfinite(m))),
                             'mean_rate': float(np.nanmean(spk)),
                             'peak_lag_s': summ.pop('peak_lag_bins') * bin_size, **summ})
                curves[(row['unit_id'], cam, cond)] = {'r': r, 'lags_s': lags * bin_size, 'null': null}
        print(f'  {cam}: done')

    if not rows:
        return None
    res = pd.DataFrame(rows)
    out_dir = os.path.join(sdir['processed_dir'], 'motion_energy')
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, f'{session}_me_unit_corr.csv'), index=False)
    with open(os.path.join(out_dir, f'{session}_me_xcorr.pkl'), 'wb') as f:
        pickle.dump(curves, f)
    if plot:
        plot_session_summary(session, res, curves, os.path.join(out_dir, f'{session}_me_corr.pdf'))
    return res


def plot_session_summary(session, res, curves, out_file, condition='spont'):
    cams = [c for c in CAMERAS if c in res['camera'].values]
    fig, axes = plt.subplots(2, len(cams), figsize=(4.2 * len(cams), 8), squeeze=False)
    for j, cam in enumerate(cams):
        sub = res[(res['camera'] == cam) & (res['condition'] == condition)].sort_values('r0')
        if len(sub) == 0:
            continue
        mat = np.vstack([curves[(u, cam, condition)]['r'] for u in sub['unit_id']])
        lags = curves[(sub['unit_id'].iloc[0], cam, condition)]['lags_s']
        ax = axes[0, j]
        im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-0.5, vmax=0.5,
                       extent=[lags[0], lags[-1], len(sub), 0])
        ax.axvline(0, color='k', lw=0.5)
        ax.set_title(f'{cam}\nr(lag), {condition}; +lag = motion after spikes', fontsize=8)
        ax.set_xlabel('lag (s)')
        ax.set_ylabel('unit (sorted by r0)')
        if j == len(cams) - 1:
            fig.colorbar(im, ax=ax, label='Pearson r')
        ax = axes[1, j]
        y = np.arange(len(sub))
        sig = (sub['p0'] < 0.05).values
        ax.barh(y, sub['r0'], color=np.where(sig, 'tab:red', 'lightgray'))
        ax.plot(2 * sub['null_r0_sd'], y, 'k.', ms=2)
        ax.plot(-2 * sub['null_r0_sd'], y, 'k.', ms=2)
        ax.axvline(0, color='k', lw=0.5)
        ax.set_xlabel('r at lag 0 (red: p<0.05; dots: ±2 SD of shift null)')
        ax.set_ylabel('unit (sorted)')
    fig.suptitle(f'{session}: tagged-unit spike rate vs motion energy', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('session')
    ap.add_argument('--bin', type=float, default=0.5)
    ap.add_argument('--max-lag', type=float, default=10.0)
    ap.add_argument('--n-shuf', type=int, default=200)
    ap.add_argument('--data-type', default='curated')
    ap.add_argument('--criteria', default=None, help='criteria name in session_combine/metrics, e.g. waveform_low_DRN')
    ap.add_argument('--all-units', action='store_true', help='do not restrict to opto_pass units')
    a = ap.parse_args()
    motion_energy_unit_correlation(a.session, bin_size=a.bin, max_lag_s=a.max_lag, n_shuf=a.n_shuf,
                                   data_type=a.data_type, tagged_only=not a.all_units, criteria=a.criteria)
