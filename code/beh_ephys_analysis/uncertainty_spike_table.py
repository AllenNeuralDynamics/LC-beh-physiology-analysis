"""Per-trial spike rates of DRN units in uncertainty windows, joined to EU / UU.

For each unit and trial, spikes are counted in every window of utils/uncertainty_windows.py
(defaults: fast_EU = 0-0.5 s from go cue, fast_UU = 0-1 s after first lick, slow_EU = -2-0 s before
go cue) and merged with scratch/<ani>/<session>/behavior/<session>_uncertainty.csv
(compute_uncertainty_all.py). Windows are not hard coded: override them per run.

Output (OUT_DIR): unit_trial_uncertainty_rates.csv   one row per unit x trial (all NWB trials)
    session, unit_id, tagged, trial, go_cue, first_lick, outcome, animal_response, in_model,
    eu_filled, EU, UU, aN, pe, Qdiff, rate_<window> ...
  unit_window_corr.csv                    per unit x window: Spearman rho / p / n of rate vs the window's var
  windows.json                            the windows used, so a table is always reproducible

Spike times are cut to the unit's stable period (same ephys_cut as unit_summary_DRN); windows that
are not fully inside it are NaN.

    python uncertainty_spike_table.py
    python uncertainty_spike_table.py --window fast_EU=go_cue,0,0.3,EU --window pre_UU=outcome,-1,0,UU
    python uncertainty_spike_table.py --windows-json my_windows.json --sessions behavior_808650_2025-09-24_12-38-00
    python uncertainty_spike_table.py --units all     # every unit, not just tagged
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unit_summary_DRN as usd
from utils.beh_functions import session_dirs, get_unit_tbl
from utils.ephys_functions import load_drift
from utils.uncertainty_windows import load_windows, windows_to_json, first_lick_times, window_rates
from aind_dynamic_foraging_data_utils.nwb_utils import load_nwb_from_filename

SCRATCH = '/root/capsule/scratch'
OUT_DIR = os.path.join(SCRATCH, 'combined', 'uncertainty_spikes')
DATA_TYPE = 'raw'
UNC_COLS = ['EU', 'UU', 'aN', 'pe', 'Qdiff']


def unit_cut(session, unit_id):
    drift = load_drift(session, unit_id, data_type=DATA_TYPE)
    if drift is not None:
        return list(drift['ephys_cut'])
    return usd.nontagged_drift_cut(session, unit_id, DATA_TYPE)


def session_events(session, unc):
    """go cue / first lick / outcome time per NWB trial (rows aligned with the uncertainty csv)."""
    nwb = load_nwb_from_filename(session_dirs(session)['nwb_beh'])
    trials = nwb.trials.to_dataframe().reset_index(drop=True)
    assert len(trials) == len(unc), f'{session}: nwb {len(trials)} trials vs uncertainty {len(unc)}'
    assert np.allclose(trials['goCue_start_time'], unc['goCue_start_time'], equal_nan=True)
    resp_win = trials['response_duration'].values if 'response_duration' in trials else np.full(len(trials), 1.0)
    lick = first_lick_times(trials['goCue_start_time'].values, trials['animal_response'].values,
                            nwb.acquisition['left_lick_time'].timestamps[:],
                            nwb.acquisition['right_lick_time'].timestamps[:], resp_win)
    return {'go_cue': trials['goCue_start_time'].values, 'first_lick': lick,
            'outcome': trials['reward_outcome_time'].values}


def process_session(session, units, windows):
    ani = session_dirs(session)['aniID']
    unc_file = os.path.join(SCRATCH, ani, session, 'behavior', f'{session}_uncertainty.csv')
    if not os.path.exists(unc_file):
        print(f'{session}: no uncertainty csv, skipping')
        return None
    unc = pd.read_csv(unc_file)
    events = session_events(session, unc)
    unit_tbl = get_unit_tbl(session, DATA_TYPE, summary=False)
    base = pd.DataFrame({'trial': unc['trial'], 'go_cue': events['go_cue'], 'first_lick': events['first_lick'],
                         'outcome': events['outcome'], 'animal_response': unc['animal_response'],
                         'in_model': unc['in_model'], 'eu_filled': unc['eu_filled']})
    base = pd.concat([base, unc[UNC_COLS]], axis=1)
    frames = []
    for unit_id in units:
        row = unit_tbl[unit_tbl['unit_id'] == unit_id]
        if len(row) == 0:
            print(f'{session} unit {unit_id}: not in unit table')
            continue
        spikes = row['spike_times'].values[0]
        cut = unit_cut(session, unit_id)
        df = base.copy()
        df.insert(0, 'unit_id', unit_id)
        df.insert(0, 'session', session)
        df.insert(2, 'tagged', usd.is_tagged(session, unit_id))
        for name, spec in windows.items():
            df[f'rate_{name}'] = window_rates(spikes, events[spec.event], spec, cut)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def correlations(table, windows):
    rows = []
    for (session, unit_id), g in table.groupby(['session', 'unit_id']):
        for name, spec in windows.items():
            d = g[[f'rate_{name}', spec.var]].dropna()
            rho = p = np.nan
            if len(d) >= 10 and d[f'rate_{name}'].nunique() > 1 and d[spec.var].nunique() > 1:
                rho, p = spearmanr(d[f'rate_{name}'], d[spec.var])
            rows.append(dict(session=session, unit_id=unit_id, window=name, var=spec.var,
                             rho=rho, p=p, n=len(d)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows-json', help='JSON of windows replacing the defaults')
    ap.add_argument('--window', action='append', default=[], metavar='NAME=EVENT,T0,T1,VAR',
                    help='add/replace one window (repeatable)')
    ap.add_argument('--sessions', nargs='*', help='default: every session with units to analyze')
    ap.add_argument('--units', choices=['tagged', 'all'], default='tagged')
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args()

    windows = load_windows(args.windows_json, args.window)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'windows.json'), 'w') as f:
        json.dump(windows_to_json(windows), f, indent=2)
    print('windows:', windows_to_json(windows))

    tagged = usd.tagged_ccf()
    sessions = args.sessions or sorted(tagged['session'].unique())
    frames = []
    for session in sessions:
        if args.units == 'tagged':
            units = tagged.loc[tagged['session'] == session, 'unit'].astype(int).tolist()
        else:
            units = get_unit_tbl(session, DATA_TYPE, summary=False)['unit_id'].astype(int).tolist()
        try:
            out = process_session(session, units, windows)
        except Exception as e:
            print(f'{session}: FAILED {type(e).__name__}: {e}')
            continue
        if out is not None:
            frames.append(out)
            print(f'{session}: {len(units)} units, {len(out)} unit-trials')
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(os.path.join(args.out_dir, 'unit_trial_uncertainty_rates.csv'), index=False)
    corr = correlations(table, windows)
    corr.to_csv(os.path.join(args.out_dir, 'unit_window_corr.csv'), index=False)
    print(corr.groupby('window').agg(n_units=('rho', 'size'), median_rho=('rho', 'median'),
                                     frac_p05=('p', lambda x: np.nanmean(x < 0.05))).to_string())


if __name__ == '__main__':
    main()
