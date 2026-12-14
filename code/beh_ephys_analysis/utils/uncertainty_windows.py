"""Analysis windows linking DRN spiking to model uncertainty (EU / UU), after Grossman, Bari & Cohen 2021.

Every window is a WindowSpec(event, t0, t1, var): spikes are counted in [event + t0, event + t1)
(seconds) on each trial and paired with trial variable `var`. Nothing is hard coded downstream:
edit DEFAULT_WINDOWS, pass overrides on the command line (--window name=event,t0,t1,var), or load a
JSON file ({"name": {"event": ..., "t0": ..., "t1": ..., "var": ...}, ...}).

events : 'go_cue'     goCue_start_time
         'first_lick' first lick after the go cue on the chosen spout (NaN on no-response trials)
         'outcome'    reward_outcome_time
var    : column of the uncertainty table, normally 'EU' or 'UU'
"""
import json
from dataclasses import dataclass, asdict

import numpy as np

EVENTS = ('go_cue', 'first_lick', 'outcome')


@dataclass(frozen=True)
class WindowSpec:
    event: str
    t0: float
    t1: float
    var: str

    def __post_init__(self):
        if self.event not in EVENTS:
            raise ValueError(f'event {self.event!r} not in {EVENTS}')
        if not self.t1 > self.t0:
            raise ValueError(f'window needs t1 > t0, got ({self.t0}, {self.t1})')


DEFAULT_WINDOWS = {
    'fast_EU': WindowSpec('go_cue', 0.0, 0.5, 'EU'),       # 0-500 ms from go cue
    'fast_UU': WindowSpec('first_lick', 0.0, 1.0, 'UU'),   # 0-1 s after the first (response) lick
    'slow_EU': WindowSpec('go_cue', -2.0, 0.0, 'EU'),      # 2 s before the go cue
}


def parse_window(text):
    """'name=event,t0,t1,var' -> (name, WindowSpec)."""
    name, rest = text.split('=', 1)
    event, t0, t1, var = rest.split(',')
    return name.strip(), WindowSpec(event.strip(), float(t0), float(t1), var.strip())


def load_windows(json_file=None, overrides=()):
    """DEFAULT_WINDOWS, replaced wholesale by json_file if given, then updated by overrides."""
    if json_file:
        with open(json_file) as f:
            windows = {k: WindowSpec(**v) for k, v in json.load(f).items()}
    else:
        windows = dict(DEFAULT_WINDOWS)
    windows.update(parse_window(o) for o in overrides)
    return windows


def windows_to_json(windows):
    return {k: asdict(v) for k, v in windows.items()}


def first_lick_times(go_cue, animal_response, left_licks, right_licks, response_window):
    """First lick after each go cue on the spout the animal chose (0 = left, 1 = right), within
    `response_window` s (and before the next go cue). Using the chosen spout avoids picking up
    cross-talk licks on the other spout. NaN for no-response trials or if no lick is found."""
    go_cue = np.asarray(go_cue, float)
    out = np.full(len(go_cue), np.nan)
    nxt = np.append(go_cue[1:], np.inf)
    lick_sets = {0: np.sort(np.asarray(left_licks, float)), 1: np.sort(np.asarray(right_licks, float))}
    for i, (g, resp) in enumerate(zip(go_cue, animal_response)):
        if resp not in lick_sets:
            continue
        licks = lick_sets[int(resp)]
        j = np.searchsorted(licks, g)
        if j < len(licks) and licks[j] < min(g + response_window[i], nxt[i]):
            out[i] = licks[j]
    return out


def window_rates(spike_times, event_times, spec, valid_range=(None, None)):
    """Per-trial firing rate (Hz) in [event + t0, event + t1). NaN where the event is NaN or the
    window falls outside valid_range (the unit's stable period), so partial windows are never used."""
    spikes = np.sort(np.asarray(spike_times, float))
    ev = np.asarray(event_times, float)
    lo, hi = ev + spec.t0, ev + spec.t1
    rate = (np.searchsorted(spikes, hi) - np.searchsorted(spikes, lo)) / (spec.t1 - spec.t0)
    ok = np.isfinite(ev)
    if valid_range[0] is not None:
        ok &= lo >= valid_range[0]
    if valid_range[1] is not None:
        ok &= hi <= valid_range[1]
    return np.where(ok, rate, np.nan)
