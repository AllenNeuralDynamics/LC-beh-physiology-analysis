"""Helpers for loading and binning video motion energy (aind-motion-energy output).

Data layout (mounted by data_management/mount_data_multi_DRN.py, column 'motion_energy'):
    /root/capsule/data/<session>_motion_energy/<Camera>_motion_energy.npz   (me, me_clean, keyframe_mask, ...)
    /root/capsule/data/<session>_raw_data/behavior-videos/<Camera>/metadata.csv  (ReferenceTime per frame)

Frame i of the npz corresponds to row i of metadata.csv. ReferenceTime is on the same
Harp clock as the ephys-aligned spike times / NWB trial times, so no extra alignment is applied.
"""
import os
import sys
import numpy as np
import pandas as pd

DATA_ROOT = '/root/capsule/data'
CAMERAS = ['BodyCamera', 'BottomCamera', 'SideCameraLeft', 'SideCameraRight']


def load_motion_energy(session, camera, data_root=DATA_ROOT, use_clean=True):
    """Load one camera's motion energy with Harp-clock frame times.

    Returns dict(times, me, fps) or None if files are missing. The first frame (NaN by
    construction: no previous frame to difference against) is dropped. With use_clean=True
    the keyframe-corrected trace `me_clean` is used (H.264 keyframes cause artifacts).
    """
    me_dir = os.path.join(data_root, f'{session}_motion_energy')
    npz_file = os.path.join(me_dir, f'{camera}_motion_energy.npz')
    meta_file = os.path.join(data_root, f'{session}_raw_data', 'behavior-videos', camera, 'metadata.csv')
    if not (os.path.exists(npz_file) and os.path.exists(meta_file)):
        print(f'{session}: motion energy or frame metadata missing for {camera}')
        return None
    z = np.load(npz_file)
    me = z['me_clean' if use_clean else 'me'][:, 0].astype(np.float64)
    times = pd.read_csv(meta_file, usecols=['ReferenceTime'])['ReferenceTime'].values.astype(np.float64)
    if len(times) != len(me):
        # frame-to-row correspondence is the whole basis of the alignment: refuse to guess
        print(f'{session} {camera}: {len(me)} ME samples vs {len(times)} frame times, skipping')
        return None
    keep = np.isfinite(me)
    return {'times': times[keep], 'me': me[keep], 'fps': 1.0 / np.median(np.diff(times))}


def bin_mean(times, values, edges):
    """Mean of `values` in [edges[i], edges[i+1]) via cumulative sums (fast for 2-3M samples).

    Bins with no samples (outside camera coverage) are NaN.
    """
    idx = np.searchsorted(times, edges, side='left')
    csum = np.concatenate([[0.0], np.cumsum(values)])
    counts = np.diff(idx)
    sums = csum[idx[1:]] - csum[idx[:-1]]
    out = np.full(len(counts), np.nan)
    ok = counts > 0
    out[ok] = sums[ok] / counts[ok]
    return out


def bin_spike_rate(spike_times, edges):
    """Spike rate (Hz) in each [edges[i], edges[i+1]) bin."""
    idx = np.searchsorted(spike_times, edges, side='left')
    return np.diff(idx) / np.diff(edges)


def trial_overlap_mask(edges, go_cues, pre=-0.01, post=3.5):
    """True for bins that overlap any [goCue+pre, goCue+post] trial window."""
    starts = np.sort(np.asarray(go_cues) + pre)
    ends = starts - pre + post
    bin_lo, bin_hi = edges[:-1], edges[1:]
    # last trial starting before each bin ends; overlap if it ends after the bin starts.
    # Check the one before too for safety (windows are shorter than the ITI, so rarely needed).
    j = np.searchsorted(starts, bin_hi, side='left') - 1
    mask = np.zeros(len(bin_lo), dtype=bool)
    for k in (0, 1):
        jj = j - k
        valid = jj >= 0
        mask[valid] |= ends[jj[valid]] > bin_lo[valid]
    return mask


def detrend_linear(y, t):
    """Remove a least-squares line (NaN-aware). Slow drift in rate/ME is not behavior."""
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return y
    c = np.polyfit(t[ok], y[ok], 1)
    return y - np.polyval(c, t)


# ---------------------------------------------------------------------------------------------
# Unit selection from the session_combine criteria files
# ---------------------------------------------------------------------------------------------
METRICS_DIR = '/root/capsule/code/beh_ephys_analysis/session_combine/metrics'


def list_criteria(metrics_dir=METRICS_DIR):
    """Names of available criteria files (session_combine/metrics/*.json)."""
    return sorted(f[:-5] for f in os.listdir(metrics_dir) if f.endswith('.json'))


def select_units_by_criteria(criteria_name, include_nonopto=False, verbose=False):
    """Apply a session_combine/metrics/<criteria_name>.json to the combined unit table.

    Returns a DataFrame with columns ['session', 'unit_id'] for the units that pass
    (same rule as the manuscript notebooks: apply_qc 'selected', i.e. QC bounds AND the opto/tagging
    criteria). include_nonopto=True uses 'selected_no_opto' (QC bounds only, i.e. also untagged units
    that pass waveform QC) - those units are NOT in the per-session tagged tables the motion energy
    analysis reads, so this only matters for results tables / future runs with --all-units.
    """
    import io, json, pickle, contextlib
    from utils.combine_tools import apply_qc
    from utils.capsule_migration import capsule_directories
    import matplotlib.pyplot as plt

    dirs = capsule_directories()
    with open(os.path.join(dirs['manuscript_fig_prep_dir'], 'combined_unit_tbl', 'combined_unit_tbl.pkl'), 'rb') as f:
        tbl = pickle.load(f)
    with open(os.path.join(METRICS_DIR, f'{criteria_name}.json')) as f:
        constraints = json.load(f)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink if not verbose else sys.stdout):
        tbl = apply_qc(tbl, constraints, plot_all=False, plot_half=False)[1]   # apply_qc adds the 'selected*' columns
    plt.close('all')
    col = 'selected_no_opto' if include_nonopto else 'selected'
    out = tbl.loc[tbl[col].astype(bool), ['session', 'unit']].rename(columns={'unit': 'unit_id'})
    return out.reset_index(drop=True)
