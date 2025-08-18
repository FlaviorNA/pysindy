#!/usr/bin/env python3
# scripts/collect_profile.py
"""
Generate a comprehensive speed command profile for reaction wheels.

Segments included (in order):
  1) Zero dwell + micro dither near 0 rpm  (friction near zero)
  2) Small steps (±5% max) with holds
  3) Large steps (0.25/0.5/0.75/1.0 of max), both polarities
  4) Ramp up to +max and down to -max at given slew (optional cap)
  5) Multisine around 0 rpm (broadband, controlled spectrum)
  6) Log chirp (0.005→0.5 Hz) around 0 rpm
  7) PRBS about 0 rpm (bit period controls spectrum)
  8) Near-limit dithers around ±0.95*max
  9) Cool-down ramp to 0 rpm

Outputs:
  CSV with columns: time_s, speed_cmd_rpm, segment
  A plot of speed_cmd_rpm vs time

Units:
  - Speeds in rpm
  - Time in seconds

Usage:
  python scripts/collect_profile.py --max-speed-rpm 6000
  # Optional knobs:
  --dt 0.1 --outfile data/speed_profile.csv --seed 42
  --max-slew-rpmps 500     # rate-limit the command (optional)
  --no-negative            # avoid negative speeds if wheel is uni-directional
"""

from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class Segment:
    name: str
    t: np.ndarray
    s: np.ndarray  # speed command [rpm], same length as t


def _clamp(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.minimum(np.maximum(arr, lo), hi)


def _rate_limit(s: np.ndarray, dt: float, max_slew: float) -> np.ndarray:
    """Apply symmetric slew rate limit [rpm] to the command."""
    if max_slew <= 0:
        return s
    out = np.copy(s)
    for i in range(1, len(out)):
        dv = out[i] - out[i - 1]
        dv = np.clip(dv, -max_slew * dt, max_slew * dt)
        out[i] = out[i - 1] + dv
    return out


def dwell(name: str, level: float, dur: float, dt: float) -> Segment:
    t = np.arange(0.0, dur, dt)
    s = np.full_like(t, fill_value=level, dtype=float)
    return Segment(name, t, s)


def sinusoid(name: str, amp: float, freq: float, dur: float,
             dt: float, offset: float = 0.0, phase: float = 0.0) -> Segment:
    t = np.arange(0.0, dur, dt)
    s = offset + amp * np.sin(2 * math.pi * freq * t + phase)
    return Segment(name, t, s)


def multisine(name: str, amps: List[float], freqs: List[float], dur: float,
              dt: float, offset: float = 0.0, seed: int = 0) -> Segment:
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, dur, dt)
    s = np.full_like(t, offset, dtype=float)
    for a, f in zip(amps, freqs):
        phase = rng.uniform(0, 2 * math.pi)
        s += a * np.sin(2 * math.pi * f * t + phase)
    return Segment(name, t, s)


def chirp_log(name: str, amp: float, f0: float, f1: float,
              dur: float, dt: float, offset: float = 0.0) -> Segment:
    """Logarithmic chirp from f0 to f1 Hz over dur seconds."""
    t = np.arange(0.0, dur, dt)
    # Avoid f0 == 0; use log-space sweep
    k = math.log(f1 / f0) / dur
    inst_phase = 2 * math.pi * (f0 * (np.exp(k * t) - 1) / k)
    s = offset + amp * np.sin(inst_phase)
    return Segment(name, t, s)


def ramp(name: str, start: float, stop: float, slew: float, dt: float) -> Segment:
    """Generate a constant-slew ramp [rpm/s]."""
    if slew <= 0:
        raise ValueError("slew must be > 0")
    dur = abs(stop - start) / slew if slew > 0 else 0.0
    t = np.arange(0.0, max(dt, dur) + 1e-9, dt)
    s = np.linspace(start, stop, num=len(t))
    return Segment(name, t, s)


def step_train(name: str, levels: List[float], hold_s: float, dt: float) -> Segment:
    """Contiguous step train: each 'level' is held for hold_s, then
    the next level begins. Produces strictly increasing time."""
    levels = np.asarray(levels, dtype=float)
    n = len(levels)
    samples_per_hold = max(1, int(round(hold_s / dt)))

    s = np.repeat(levels, repeats=samples_per_hold)
    t = np.arange(len(s), dtype=float) * dt
    return Segment(name, t, s)

def incremental_steps(name: str, vmax: float, n_steps: int,
                      hold_s: float, dt: float) -> Segment:
    """
    Incremental step sequence: ramp up from 0 to +vmax in n_steps,
    then step down to -vmax with the same step size.

    Parameters
    ----------
    name : str
        Name of the segment.
    vmax : float
        Maximum wheel speed [rpm].
    n_steps : int
        Number of steps in the positive ramp.
    hold_s : float
        Hold time for each step [s].
    dt : float
        Sampling interval [s].
    """
    # Step size
    step = vmax / n_steps

    # Up: 0 → +vmax
    up_levels = [i * step for i in range(n_steps + 1)]

    # Down: from +vmax → -vmax
    down_levels = [vmax - i * step for i in range(2 * n_steps + 1)]

    # Concatenate up and down levels
    levels = np.concatenate([up_levels, down_levels])

    return step_train(name, levels, hold_s, dt)


def prbs(name: str, amp: float, bit_period: float, dur: float,
         dt: float, seed: int = 0, offset: float = 0.0) -> Segment:
    """Simple PRBS-like sequence: random ±amp with fixed bit period."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, dur, dt)
    nbits = max(1, int(dur / bit_period))
    bits = rng.choice([-1.0, 1.0], size=nbits)
    # Hold each bit for its period
    s = np.repeat(bits, repeats=max(1, int(bit_period / dt)))
    s = s[: len(t)]
    s = offset + amp * s
    return Segment(name, t, s)


def build_profile(max_speed: float, dt: float, allow_negative: bool,
                  max_slew: float, seed: int) -> Tuple[np.ndarray, np.ndarray,
                                                       List[str]]:
    segs: List[Segment] = []
    sign = 1.0 if not allow_negative else 1.0  # keep API symmetrical

    # 1) Zero dwell + micro dither (friction near zero)
    segs.append(dwell("zero_dwell", 0.0, dur=20.0, dt=dt))
    segs.append(sinusoid("zero_dither", amp=0.02 * max_speed,
                         freq=0.2, dur=30.0, dt=dt, offset=0.0))

    # 2) Small steps ±5% max, 5 s holds
    small = 0.05 * max_speed
    levels = [0, small, -small, 2 * small, -2 * small, 0, small, -small, 0]
    if not allow_negative:
        levels = [0, small, 2 * small, 0, small, 0]
    segs.append(step_train("small_steps", levels, hold_s=5.0, dt=dt))

    # 2c) Full incremental staircase: 0 → +max → -max
    segs.append(
        incremental_steps(
            "full_staircase",
            vmax=max_speed,
            n_steps=10,     # number of steps up
            hold_s=5.0,     # seconds to hold each step
            dt=dt,
        )
    )


    # 3) Large steps: sequential up to +max (and −max if allowed)
    fracs = [0.25, 0.5, 0.75, 1.0]
    levels = [0.0]

    # Positive side
    for k in fracs:
        levels.append(k * max_speed)
        levels.append(0.0)

    # Negative side if allowed
    if allow_negative:
        for k in fracs:
            levels.append(-k * max_speed)
            levels.append(0.0)

    segs.append(step_train("large_steps", levels, hold_s=12.0, dt=dt))

    # 4) Ramps up/down at target slew
    slew = max_slew if max_slew > 0 else 200.0  # rpm/s default
    segs.append(ramp("ramp_up", 0.0, sign * max_speed, slew, dt))
    if allow_negative:
        segs.append(ramp("ramp_down", sign * max_speed, -sign * max_speed,
                         slew, dt))
        segs.append(ramp("ramp_to_zero", -sign * max_speed, 0.0, slew, dt))
    else:
        segs.append(ramp("ramp_to_zero", sign * max_speed, 0.0, slew, dt))

    # 5) Multisine (broadband around 0 rpm)
    freqs = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]  # Hz
    amps = [0.6 * max_speed / len(freqs)] * len(freqs)
    segs.append(multisine("multisine", amps, freqs, dur=240.0, dt=dt,
                          offset=0.0, seed=seed))

    # 6) Log chirp 0.005→0.5 Hz
    segs.append(chirp_log("chirp", amp=0.5 * max_speed, f0=0.005, f1=0.5,
                          dur=180.0, dt=dt, offset=0.0))

    # 7) PRBS around 0 rpm
    segs.append(prbs("prbs", amp=0.6 * max_speed, bit_period=1.5,
                     dur=240.0, dt=dt, seed=seed, offset=0.0))

    # 8) Near-limit dithers at ±0.95*max
    edge_amp = 0.05 * max_speed
    segs.append(sinusoid("edge_dither_pos", amp=edge_amp, freq=0.15,
                         dur=60.0, dt=dt, offset=0.95 * sign * max_speed))
    if allow_negative:
        segs.append(sinusoid("edge_dither_neg", amp=edge_amp, freq=0.15,
                             dur=60.0, dt=dt, offset=-0.95 * sign * max_speed))

    # 9) Cool-down to 0 rpm (ramp)
    segs.append(ramp("cooldown", segs[-1].s[-1], 0.0, slew, dt))

    # Concatenate all segments
    t_all: List[np.ndarray] = []
    s_all: List[np.ndarray] = []
    names: List[str] = []
    t_offset = 0.0
    for sg in segs:
        t_all.append(t_offset + sg.t)
        s_all.append(sg.s)
        names += [sg.name] * len(sg.t)
        t_offset += sg.t[-1] + dt  # ensure contiguous time

    t = np.concatenate(t_all)
    s = np.concatenate(s_all)

    # Clamp to allowed range
    lo = 0.0 if not allow_negative else -max_speed
    hi = max_speed
    s = _clamp(s, lo, hi)

    # Optional rate limit on the final command
    if max_slew > 0:
        s = _rate_limit(s, dt, max_slew)

    return t, s, names


def main():
    ap = argparse.ArgumentParser(
        description="Generate a speed command profile for RW tests."
    )
    ap.add_argument("--max-speed-rpm", type=float, required=True,
                    help="Maximum allowable wheel speed (rpm).")
    ap.add_argument("--dt", type=float, default=0.1,
                    help="Command sample period in seconds.")
    ap.add_argument("--outfile", type=str, default="data/speed_profile.csv",
                    help="CSV output file path.")
    ap.add_argument("--seed", type=int, default=1,
                    help="Random seed for phases/PRBS.")
    ap.add_argument("--max-slew-rpmps", type=float, default=0.0,
                    help="Optional slew limit [rpm/s] applied to the command.")
    ap.add_argument("--no-negative", action="store_true",
                    help="Disallow negative speeds (uni-directional wheel).")
    args = ap.parse_args()

    allow_negative = not args.no_negative

    t, s, names = build_profile(
        max_speed=args.max_speed_rpm,
        dt=args.dt,
        allow_negative=allow_negative,
        max_slew=args.max_slew_rpmps,
        seed=args.seed,
    )

    df = pd.DataFrame(
        {"time_s": t, "speed_cmd_rpm": s, "segment": names}
    )
    # Ensure output dir exists
    import os
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    df.to_csv(args.outfile, index=False)
    print(f"Saved profile: {args.outfile}")
    dur_min = t[-1] / 60.0
    print(f"Total duration: {dur_min:.1f} min, samples: {len(t)}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, s, lw=1.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Speed command [rpm]")
    ax.set_title("Reaction Wheel Speed Command Profile")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    # Optional: show colored bands per segment (lightweight legend)
    # We only annotate a few to avoid clutter
    for idx in range(0, len(t), max(1, len(t) // 20)):
        ax.annotate(names[idx], (t[idx], s[idx]),
                    fontsize=7, alpha=0.6, rotation=30)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
