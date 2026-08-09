# -*- coding: utf-8 -*-
"""
============================================================================
MONTE-CARLO ABLATION 3 — THREE-LAYER VERTIPORT  (Poisson, T = 75 s)
============================================================================
BASE SCENARIO:  NO WIND, ALL EQUAL PRIORITY (alpha = 1)
STRUCTURE:      S3 → S2 → S1 → Pad  (3 holding rings + pad)
ARRIVAL:        Poisson, T = 75 s (fixed)
DIRECTIONS:     uniform over the 16 S3 outer slots (isotropic)

RESEARCH QUESTION:
How does adding a THIRD holding ring affect operational time at heavy load?

The 3-layer geometry:
  S3 (outermost): R=800m, Z=350m, 16 slots (22.5° spacing)
  S2 (middle)   : R=500m, Z=200m,  8 slots (45° spacing)
  S1 (inner)    : R=200m, Z=100m,  4 slots (90° spacing)
  Pad           : origin

This uses the REAL 3-layer scheduler (find_earliest_feasible_schedule_3layer)
with all constraints (C2/C3/C4/C5/C9) enforced at all three ring levels.
============================================================================
"""

import os
import sys

# ---------------------------------------------------------------------------
# All three files (uam_base_3layers.py, base_3layers.py, poisson_3layer.py)
# live in the SAME folder:
#   D:\...\Ablation Study\3layer\
# so the engine is loaded directly from _THIS_DIR (no sibling Base\ needed).
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from uam_base_3layers import UAVTMSConfig
import base_3layers as mc

# ===========================================================================
# EXPERIMENT CONFIGURATION
# ===========================================================================
UAVTMSConfig.WIND_SPEED = 0.0
UAVTMSConfig.WIND_DIRECTION_DEG = 90.0

# --- ENABLE 3-LAYER MODE --------------------------------------------------
UAVTMSConfig.NUM_RINGS = 3    # activates S3→S2→S1→Pad chain

# --- fixed arrival rate: T = 75 s -----------------------------------------
T_FIXED = 75.0
LAM_FIXED = 1.0 / T_FIXED

N_REPLICATIONS  = 300
HORIZON         = 3600.0
WARMUP_DISCARD  = 5
BASE_SEED       = 20260101

# Outputs go into this script's own folder (the 3layer\ folder)
OUTDIR      = _THIS_DIR
FILE_PREFIX = "3layer"   # all output files named  3layer_*.csv / 3layer_*.png

STUDY_TITLE = ("Ablation Study 3 - Three-layer vertiport  "
               "(T=75s, no wind, equal priority)")


def main():
    cfg = UAVTMSConfig()
    mc.set_study_label(STUDY_TITLE)

    cap = mc.theoretical_capacity(cfg)
    rho = LAM_FIXED / cap['mu_spread']

    banner = [
        "=" * 100,
        "MONTE-CARLO ABLATION 3 - THREE-LAYER VERTIPORT (S3→S2→S1→Pad)",
        "=" * 100,
        f"NUM_RINGS = {cfg.NUM_RINGS}  (S3: {len(cfg.S3_SECTORS)} slots, "
        f"S2: {len(cfg.OUTER_SECTORS)} slots, S1: {len(cfg.INNER_SECTORS)} slots)",
        f"S3: R={cfg.R_S3}m Z={cfg.Z_S3}m  |  S2: R={cfg.R_OUTER}m Z={cfg.Z_OUTER}m  "
        f"|  S1: R={cfg.R_INNER}m Z={cfg.Z_INNER}m",
        f"Arrival: Poisson T={T_FIXED:.0f}s  lambda={LAM_FIXED:.6f}/s  rho={rho:.3f}",
        f"sep_spread={cap['sep_spread']:.2f}s  mu={cap['mu_spread']*60:.4f}/min",
        "",
        f"Replications: {N_REPLICATIONS}  Horizon: {HORIZON:.0f}s  "
        f"Warmup discard: {WARMUP_DISCARD}  Seed: {BASE_SEED}",
    ]
    print("\n".join(banner))
    print()

    label = f"3-layer T={T_FIXED:.0f}s"
    configurations = [{
        'label': label,
        'lam': LAM_FIXED,
        'make_sampler': lambda rng: mc.uniform_sector_sampler(cfg, rng),
    }]
    labels = [label]

    print("Running replications ...")
    results = mc.run_study(cfg, configurations, N_REPLICATIONS, HORIZON,
                           BASE_SEED, WARMUP_DISCARD, label_key='config')

    mc.write_reports(results, labels, OUTDIR, FILE_PREFIX,
                     param_name='config', param_values=labels,
                     header_lines=banner)

    _op = [r['completion'] for r in results[label]['per_ac']]
    print(f"\n[check] operational time: min={min(_op):.1f}s  "
          f"mean={sum(_op)/len(_op):.1f}s  max={max(_op):.1f}s\n")

    XL = "operational time  C = t0 - ETA  [s]"
    PD = "3-layer vertiport (S3\u2192S2\u2192S1\u2192Pad)"

    # Compute max operational time across all configurations
    max_op = max(max(r['completion'] for r in results[lb]['per_ac']) for lb in labels)
    xmax = max(600.0, max_op)

    mc.plot_histogram(
        results, labels, 'completion',
        "Histogram of operational time (3-layer vertiport)",
        XL,
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_histogram.png"),
        param_definition=PD, xmax=xmax)
    mc.plot_kde(
        results, labels, 'completion',
        "KDE of operational time (3-layer vertiport)",
        XL,
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_kde.png"),
        param_definition=PD, xmax=600.0)

    mc.plot_gamma_fit(
        results, labels, 'completion',
        "Gamma fit (3-layer vertiport)",
        XL,
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_gamma_fit.png"),
        param_definition=PD, xmax=600.0)

    mc.plot_boxplots(
        results, labels,
        "Operational time (3-layer vertiport)",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_boxplots.png"),
        metric='completion', ylabel='Operational time [s]',
        param_definition=PD)

    mc.write_computation_time(results, labels, OUTDIR, FILE_PREFIX,
                              param_name='config', param_values=labels)

    mc.plot_computation_time_boxplot(
        results, labels,
        "Computation time (3-layer vertiport)",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_computation_time_boxplots.png"),
        param_definition=PD)

    print(f"\nDone. All outputs written to:\n{OUTDIR}")


if __name__ == "__main__":
    main()