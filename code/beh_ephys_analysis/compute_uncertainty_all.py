"""Compute expected (EU) / unexpected (UU) uncertainty for every trial of every session.

Replays the stan_qLearning_7params_absPePeAN_scale_int_bias_ord model (see
utils/model_uncertainty.py) over posterior draws and maps the result back onto the
behavior NWB trial table, so it can be joined to spikes by trial index / goCue time.

Per session writes   scratch/<ani>/<session>/behavior/<session>_uncertainty.csv
Combined file        scratch/uncertainty_all_sessions.csv

One row per NWB trial (index = NWB trial index). Trials outside session_cut or
without a response (animal_response == 2) have in_model = False. Trials outside the cut are all NaN;
no-response trials inside it get EU carried forward (eu_filled = True; EU_sd stays NaN) and NaN UU.

Columns: trial, goCue_start_time, reward_outcome_time, animal_response, in_model, in_cut, eu_filled,
         EU, UU, aN, pe, Qdiff, EU_sd, UU_sd (sd across posterior draws),
         pChoice_replay_err (max |replay - saved pChoice| for the session; QC)

Session -> row of the per-session parameter arrays is the session's order in
ani_session_data.csv. Per session the replay is averaged over the same 1000 seeded posterior
draws the fitting capsule used for *_session_model_dv.csv, and must reproduce that file's `pe`
and `pChoice` (qc_ok in the summary); failing sessions are flagged and still written unless
--skip-failed.

    python code/beh_ephys_analysis/compute_uncertainty_all.py
    python code/beh_ephys_analysis/compute_uncertainty_all.py --animals 808650 --n-draws 200
"""
import argparse
import ast
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.model_uncertainty import posterior_uncertainty
from aind_dynamic_foraging_data_utils.nwb_utils import load_nwb_from_filename

DATA = '/root/capsule/data'
SCRATCH = '/root/capsule/scratch'
MODEL = 'stan_qLearning_7params_absPePeAN_scale_int_bias_ord'
PARAMS = ['aNmin', 'aP', 'aF', 'v', 'aPE', 'beta', 'bias']
QC_TOL = 1e-6


def process_animal(ani, n_draws, skip_failed):
    model_dir = os.path.join(DATA, f'{ani}_model_stan_7params', MODEL)
    if not os.path.isdir(model_dir):
        print(f'{ani}: no 7-param model dir, skipping')
        return [], []
    samples = np.load(os.path.join(model_dir, 'samples'), allow_pickle=True)
    ani_sess = pd.read_csv(os.path.join(model_dir, 'ani_session_data.csv'))
    params_sample = pd.read_csv(os.path.join(model_dir, 'params_session_sample.csv'))
    n_param_sess = samples['aP'].shape[0]
    if n_param_sess != len(ani_sess):
        print(f'{ani}: {n_param_sess} parameter rows vs {len(ani_sess)} sessions in ani_session_data.csv, skipping')
        return [], []

    frames, summary = [], []
    for sess_idx, row in ani_sess.iterrows():
        session = row['session_id']
        rec = dict(animal=ani, session=session, sess_idx=sess_idx, status='ok')
        dv_file = os.path.join(model_dir, f'{session}_session_model_dv.csv')
        nwb_file = os.path.join(SCRATCH, ani, session, 'behavior', f'{session}.nwb')
        if not os.path.exists(dv_file) or not os.path.exists(nwb_file):
            rec['status'] = 'missing ' + ('dv csv' if not os.path.exists(dv_file) else 'nwb')
            summary.append(rec)
            continue

        cut = ast.literal_eval(row['session_cut'])
        trials = load_nwb_from_filename(nwb_file).trials.to_dataframe().reset_index(drop=True)
        in_cut = np.zeros(len(trials), bool)
        in_cut[cut[0]:cut[1]] = True
        used = in_cut & (trials['animal_response'].values != 2)

        dv = pd.read_csv(dv_file, index_col=0)
        choice, outcome = dv['choice'].values, dv['outcome'].values
        if used.sum() != len(dv) or not np.array_equal(
                (trials.loc[used, 'animal_response'].values == 1).astype(float), choice):
            rec['status'] = f'trial mismatch (nwb {used.sum()} vs model {len(dv)})'
            summary.append(rec)
            continue

        mean, EU, UU = posterior_uncertainty(choice, outcome, samples, sess_idx, n_draws=n_draws)
        # QC: the draw-averaged replay must reproduce the saved dv csv (same seeded draws as the
        # fitting capsule). This checks the Stan transcription and the session -> parameter-row mapping.
        qc_err = float(max(np.nanmax(np.abs(mean['pe'].values - dv['pe'].values)),
                           np.nanmax(np.abs(mean['pChoice'].values - dv['pChoice'].values))))
        rec['qc_err'] = qc_err
        rec['qc_ok'] = qc_err < QC_TOL
        if not rec['qc_ok'] and skip_failed:
            rec['status'] = 'qc failed'
            summary.append(rec)
            continue

        out = pd.DataFrame({'animal': ani, 'session': session, 'trial': np.arange(len(trials)),
                            'goCue_start_time': trials['goCue_start_time'].values,
                            'reward_outcome_time': trials['reward_outcome_time'].values,
                            'animal_response': trials['animal_response'].values,
                            'in_model': used})
        for col in ['EU', 'UU', 'aN', 'pe', 'Qdiff', 'EU_sd', 'UU_sd']:
            out[col] = np.nan
        out.loc[used, ['EU', 'UU', 'aN', 'pe', 'Qdiff']] = mean[['EU', 'UU', 'aN', 'pe', 'Qdiff']].values
        # EU is a latent state that only updates on trials the model sees, so it is carried forward
        # over no-response trials inside the session cut: EU = EU_post of the last modeled trial
        # (initial value 0 before the first one). UU needs an outcome, so it stays NaN there.
        out['in_cut'] = in_cut
        post = pd.Series(np.nan, index=out.index)
        post[used] = mean['EU_post'].values
        carried = np.where(in_cut, post.ffill().shift(1).fillna(0.0), np.nan)
        out['eu_filled'] = in_cut & ~used
        out.loc[out['eu_filled'], 'EU'] = carried[out['eu_filled'].values]
        out.loc[used, 'EU_sd'] = EU.std(0)
        out.loc[used, 'UU_sd'] = UU.std(0)
        out['pChoice_replay_err'] = qc_err
        out.to_csv(os.path.join(SCRATCH, ani, session, 'behavior', f'{session}_uncertainty.csv'), index=False)
        frames.append(out)
        rec['n_trials'] = len(trials)
        rec['n_model'] = int(used.sum())
        summary.append(rec)
        print(f'{session}: {used.sum()} trials, qc_err={qc_err:.2e}' + ('' if rec['qc_ok'] else '  <-- QC FAILED'))
    return frames, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--animals', nargs='*', help='animal IDs (default: every animal under scratch/)')
    ap.add_argument('--n-draws', type=int, default=1000)
    ap.add_argument('--skip-failed', action='store_true', help='do not write sessions that fail the pChoice QC')
    args = ap.parse_args()

    animals = args.animals or sorted(os.path.basename(d) for d in glob.glob(f'{SCRATCH}/[0-9]*'))
    frames, summary = [], []
    for ani in animals:
        f, s = process_animal(ani, args.n_draws, args.skip_failed)
        frames += f
        summary += s

    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(SCRATCH, 'uncertainty_summary.csv'), index=False)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(os.path.join(SCRATCH, 'uncertainty_all_sessions.csv'), index=False)
    print(f'\n{len(frames)} sessions written; status counts:\n{summ["status"].value_counts().to_string()}')
    if 'qc_ok' in summ:
        bad = summ[summ['qc_ok'] == False]
        if len(bad):
            print('QC failures:\n' + bad[['session', 'sess_idx', 'qc_err']].to_string())


if __name__ == '__main__':
    main()
