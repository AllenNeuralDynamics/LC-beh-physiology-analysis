"""Recover expected / unexpected uncertainty (Grossman & Cohen) from a fitted
stan_qLearning_7params_absPePeAN_scale_int_bias_ord model by replaying the Stan
trial loop with the fitted session parameters.

EU (peBar)  : running average of |PE|, the value in force when the trial is played
UU (pePE)   : |PE_t| - EU_t  (signed, unclipped, as in the Stan code)
EU_post     : peBar after the trial's update (= EU of the next trial; used to carry EU
              across no-response trials, where the model state does not change)
aN          : adaptive negative-PE learning rate after the trial's update
"""
import numpy as np
import pandas as pd


def replay_uncertainty(choice, outcome, p, init_Q=0.0):
    """choice/outcome: 1D arrays (0=left,1=right; 0/1). p: dict-like with
    aNmin,aP,aF,v,aPE,beta,bias. Returns DataFrame, one row per trial."""
    Q = np.array([init_Q, init_Q], float)
    peBar, aN = 0.0, p['aNmin']
    rows = []
    for c, o in zip(choice, outcome):
        c = int(c)
        Qdiff = Q[1] - Q[0]
        pChoice = 1 / (1 + np.exp(-(p['beta'] * Qdiff + p['bias'])))
        eu = peBar
        k, other = (1, 0) if c == 1 else (0, 1)
        PE = o - Q[k]
        pePE = abs(PE) - peBar
        if PE < 0:
            aN = float(np.clip(p['v'] * (pePE + p['aNmin']) + (1 - p['v']) * aN, 0, 1))
            Q[k] += aN * PE * (1 - peBar)
        else:
            Q[k] += p['aP'] * PE * (1 - peBar)
        Q[other] *= p['aF']
        peBar += p['aPE'] * pePE
        rows.append(dict(EU=eu, EU_post=peBar, UU=pePE, aN=aN, pe=PE,
                         pChoice_replay=pChoice, Qdiff=Qdiff))  # pChoice_replay = P(right)
    return pd.DataFrame(rows)


def dv_draw_indices(sess_idx, n_total, n_draws=1000):
    """Posterior draws used by the fitting capsule's DV inference (sampleParams with
    randomSeed=sess_idx; np.random.random_integers(0, n-1, k) == randint(0, n, k)).
    Using the same draws makes the replay reproduce *_session_model_dv.csv exactly."""
    np.random.seed(sess_idx)
    return np.random.randint(0, n_total, n_draws)


def posterior_uncertainty(choice, outcome, samples, sess_idx, n_draws=1000):
    """Replay over the DV-inference posterior draws; returns (mean_df, per-draw EU, per-draw UU).
    mean_df also has pChoice (P of the chosen side) and Q_l/Q_r-free summaries averaged over draws,
    exactly as in the saved dv csv.
    samples: dict loaded from the model dir's `samples` file (np.load allow_pickle).
    sess_idx: session's row index in the per-session parameter arrays (= order in ani_session_data.csv)."""
    idx = dv_draw_indices(sess_idx, samples['log_lik'].shape[1], n_draws)
    choice = np.asarray(choice)
    outs = []
    for i in idx:
        p = {k: samples[k][sess_idx, i] for k in ['aNmin', 'aP', 'aF', 'v', 'aPE', 'beta', 'bias']}
        o = replay_uncertainty(choice, outcome, p)
        o['pChoice'] = np.where(choice == 1, o['pChoice_replay'], 1 - o['pChoice_replay'])
        outs.append(o)
    EU = np.stack([o.EU.values for o in outs]); UU = np.stack([o.UU.values for o in outs])
    mean = pd.DataFrame({k: np.mean([o[k].values for o in outs], 0)
                         for k in ['EU', 'EU_post', 'UU', 'aN', 'pe', 'pChoice', 'Qdiff']})
    return mean, EU, UU
