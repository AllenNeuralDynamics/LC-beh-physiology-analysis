"""Summarize saved motion-energy results across sessions, optionally restricted by a criteria file.

Reads <processed_dir>/motion_energy/*_me_unit_corr.csv and *_me_xcorr.pkl written by
motion_energy_analysis.py (no recomputation), keeps units passing session_combine/metrics/<criteria>.json,
and prints per-unit (camera-collapsed) movement-coupling and lag-structure summaries.

Usage:
  python motion_energy_summary.py                              # all units
  python motion_energy_summary.py --criteria waveform_low_DRN  # selected units only
  python motion_energy_summary.py --list                       # available criteria names
Writes scratch/motion_energy_summary/<criteria or all>_unit_summary.csv
"""
import os
import sys
import glob
import pickle
import argparse
import numpy as np
import pandas as pd

sys.path.append('/root/capsule/code/beh_ephys_analysis')
from utils.motion_energy_utils import select_units_by_criteria, list_criteria

SCRATCH = '/root/capsule/scratch'


def load_results(criteria=None):
    files = sorted(glob.glob(f'{SCRATCH}/*/*/motion_energy/*_me_unit_corr.csv'))
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if criteria is not None:
        keep = select_units_by_criteria(criteria)
        res = res.merge(keep.assign(_keep=True), on=['session', 'unit_id'], how='inner')
        res = res.drop(columns='_keep')
    curves = {}
    for f in files:
        sess = os.path.basename(f).replace('_me_unit_corr.csv', '')
        for (uid, cam, cond), v in pickle.load(open(f.replace('_me_unit_corr.csv', '_me_xcorr.pkl'), 'rb')).items():
            curves[(sess, uid, cam, cond)] = v
    return res, curves


def per_unit_summary(res, curves, condition='spont', asym_win=3.0):
    s = res[res['condition'] == condition]
    rows = []
    for (sess, uid), g in s.groupby(['session', 'unit_id']):
        asym = []
        for cam in g['camera']:
            c = curves[(sess, uid, cam, condition)]
            l, r = c['lags_s'], c['r']
            asym.append(np.nanmean(r[(l > 0) & (l <= asym_win)]) - np.nanmean(r[(l < 0) & (l >= -asym_win)]))
        rows.append({'session': sess, 'unit_id': uid, 'n_cams': len(g),
                     'n_sig_p0': int((g['p0'] < 0.05).sum()), 'n_sig_peak': int((g['p_peak'] < 0.05).sum()),
                     'mean_r0': g['r0'].mean(), 'mean_peak_lag_s': g['peak_lag_s'].median(),
                     'asym_pos_minus_neg': float(np.nanmean(asym))})
    return pd.DataFrame(rows)


def report(u, label):
    n = len(u)
    print(f'\n=== {label}: {n} units, {u.session.nunique()} sessions ===')
    if n == 0:
        return
    print(f'sig (p0<.05) on >=1 camera {np.mean(u.n_sig_p0 >= 1):.0%} | >=3 cameras {np.mean(u.n_sig_p0 >= 3):.0%} | all 4 {np.mean(u.n_sig_p0 == 4):.0%}')
    print(f'sig on >=3 cams & r>0: {np.mean((u.n_sig_p0 >= 3) & (u.mean_r0 > 0)):.0%} | & r<0: {np.mean((u.n_sig_p0 >= 3) & (u.mean_r0 < 0)):.0%}')
    print('mean lag-0 r  quantiles 10/25/50/75/90:', u.mean_r0.quantile([.1, .25, .5, .75, .9]).round(3).tolist())
    print(f'|mean r0| >= 0.1: {np.mean(u.mean_r0.abs() >= .1):.0%} | >= 0.2: {np.mean(u.mean_r0.abs() >= .2):.0%} | >= 0.3: {np.mean(u.mean_r0.abs() >= .3):.0%}')
    sig = u[u.n_sig_peak >= 3]
    if len(sig):
        print(f'lag asymmetry (+ = motion follows spikes) among {len(sig)} units sig-peak on >=3 cams: '
              f'median {sig.asym_pos_minus_neg.median():.3f}, {np.mean(sig.asym_pos_minus_neg > 0):.0%} positive')
    print(u.groupby('session').agg(n=('unit_id', 'size'), sig3=('n_sig_p0', lambda x: (x >= 3).mean()),
                                   med_r0=('mean_r0', 'median')).round(2).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--criteria', default=None)
    ap.add_argument('--condition', default='spont', choices=['spont', 'all'])
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        print('\n'.join(list_criteria()))
        sys.exit()
    res, curves = load_results(a.criteria)
    u = per_unit_summary(res, curves, a.condition)
    report(u, f"{a.criteria or 'all units'} ({a.condition})")
    os.makedirs(f'{SCRATCH}/motion_energy_summary', exist_ok=True)
    out = f"{SCRATCH}/motion_energy_summary/{a.criteria or 'all'}_{a.condition}_unit_summary.csv"
    u.to_csv(out, index=False)
    print('\nsaved', out)
