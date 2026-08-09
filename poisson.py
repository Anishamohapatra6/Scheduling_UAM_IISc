# -*- coding: utf-8 -*-
"""
============================================================================
MONTE-CARLO ABLATION 1 — ARRIVAL RATE  (Poisson process, lambda swept)
============================================================================
BASE SCENARIO (held fixed):  NO WIND, ALL EQUAL PRIORITY (alpha = 1)
FACTOR SWEPT:                arrival rate lambda of the Poisson process
DIRECTIONS:                  uniform over the 8 outer slots (isotropic)

----------------------------------------------------------------------------
RESEARCH QUESTION
----------------------------------------------------------------------------
How do the operational time and the waiting time of an arriving eVTOL
respond to the offered traffic load, and where does the vertiport stop
coping?  Queueing theory predicts that, for a single-server-like bottleneck,
the mean waiting time grows without bound as the offered load rho = lambda/mu
approaches 1.  This study measures that curve for the actual constrained
scheduler instead of assuming a textbook queue.

----------------------------------------------------------------------------
WHY THESE lambda VALUES (and not round numbers)
----------------------------------------------------------------------------
The arrival rates are NOT chosen arbitrarily.  They are defined as fixed
fractions rho of the vertiport's ANALYTICALLY DERIVED capacity mu, computed
at run time by base.theoretical_capacity() from constraints C2/C4/C9:

    C9 at the pad forces  e1_next >= t0_prev, and C2 gives
    t0_next = e1_next + delta^10, hence consecutive landings are separated
    by at least delta^10; C4 additionally imposes s0.  With the no-wind
    geometry this yields

        separation = max(delta^10, s0) = 55.90 s  =>  mu = 1.073 aircraft/min

Sweeping rho (not lambda) makes the experiment self-calibrating: if the
geometry, headways or descent speeds are ever changed, the same script still
probes the same *relative* load points instead of silently drifting into an
unstable or trivially empty regime.

rho = 0.15 ... 0.90 keeps every configuration provably STABLE (rho < 1) while
spanning light traffic to near-saturation, which is exactly where the
non-linear blow-up of queueing delay becomes visible.

NOTE ON THE EXISTING BASE CASE: the demo scenario in uam_base uses
lambda = 1/60 s, i.e. rho = 0.93 - deep in the congested regime.  That is
why its delays grow steadily through the run rather than settling; this
study quantifies that behaviour instead of relying on a single sample.

----------------------------------------------------------------------------
OUTPUTS (written next to this file)
----------------------------------------------------------------------------
Files are written into this script's own folder and prefixed with that
folder's name (shown below for a folder called "Poisson"):

  Poisson_summary.csv          per-configuration table (paper-ready), incl.
                               an explicit avg_delay_s column
  Poisson_per_aircraft.csv     every aircraft of every replication (raw)
  Poisson_report.txt           average-delay table, full statistics and the
                               paired common-random-numbers comparison
  Poisson_operational_histogram.png   histogram of operational time C = t0 - ETA
                                      (all 5 T values overlaid on one plot)
  Poisson_load_T60_rho0_93.png        } SIX separate histogram files, one
  Poisson_load_T75_rho0_75.png        } per load point (one aircraft
  Poisson_load_T90_rho0_62.png        } population's operational-time
  Poisson_load_T120_rho0_47.png       } distribution per file), all drawn
  Poisson_load_T150_rho0_37.png       } on identical, directly comparable
  Poisson_load_T180_rho0_31.png       } x/y axes
  Poisson_operational_kde.png         KDE of operational time C = t0 - ETA
  Poisson_operational_gamma_fit.png   Gamma-distribution fit (method of
                                      moments) of operational time
  Poisson_operational_beta_fit.png    Beta-distribution fit (method of
                                      moments) of operational time
  Poisson_summary_vs_T.png         mean+CI and p50/p90/p95 vs T
  Poisson_summary_vs_rho.png       mean+CI and p50/p90/p95 vs rho
  Poisson_boxplots.png                box plot of operational time per
                                      load point
  Poisson_computation_time.csv        per-load computation-time summary (ms)
  Poisson_computation_time_boxplots.png   box plot of per-replication
                                          computation time per load point
  Poisson_computation_time_average_vs_T.png     mean computation time vs T
  Poisson_computation_time_average_vs_rho.png   mean computation time vs rho

Run:  python MC_Poisson_ArrivalRate.py
============================================================================
"""

import os
import sys

# ---------------------------------------------------------------------------
# LOCATE THE SHARED ENGINE (uam_base.py + base.py live in "Base")
# ---------------------------------------------------------------------------
# Expected folder layout:
#
#     CASE STUDIES/
#         Ablation Study/
#             Base/      <- uam_base.py + base.py  (the shared engine)
#             Poisson/   <- MC_Poisson_ArrivalRate.py   (+ its own results)
#             Van/       <- MC_VonMises_Direction.py    (+ its own results)
#
# "Base" is located as a SIBLING of this script's folder, computed from this
# file's own path, so the whole "Ablation Study" tree can be moved or renamed
# without editing anything.  Override with the UAM_ENGINE_DIR env variable.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_DIR = os.environ.get(
    "UAM_ENGINE_DIR", os.path.join(os.path.dirname(_THIS_DIR), "Base"))
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from uam_base import UAVTMSConfig
import base as mc


# ===========================================================================
# EXPERIMENT CONFIGURATION  (the only block that defines this study)
# ===========================================================================

# --- base scenario: no wind, equal priority --------------------------------
UAVTMSConfig.WIND_SPEED = 0.0          # calm air  -> Eqs. 17-22 reduce to
UAVTMSConfig.WIND_DIRECTION_DEG = 90.0 #            the geometric baseline
# (equal priority is enforced in base by giving every aircraft alpha=1)

# --- load points, expressed as mean inter-arrival time T [seconds] ----------
# Instead of sweeping the offered load rho, this study sweeps the mean
# inter-arrival time T directly.  Lambda = 1/T (Poisson rate), and the
# implied load is rho = lambda/mu = (1/T)/(1/sep_spread) = sep_spread/T.
# T < sep_spread => rho > 1 (unstable); all T below are > sep_spread (~56 s).
T_VALUES     = [60, 75, 90, 120, 150, 180]    # mean seconds between arrivals

# --- Monte-Carlo controls --------------------------------------------------
N_REPLICATIONS  = 300      # i.i.d. sample paths per configuration.
                           # 300 gives a standard error of about sd/17, i.e.
                           # roughly +/-2 s on a mean waiting time whose
                           # across-replication sd is ~20 s: tight enough to
                           # resolve the differences between load points.
HORIZON         = 3600.0   # seconds of simulated traffic per replication
                           # (1 h). At rho=0.30 this still yields ~19
                           # aircraft, so even the lightest configuration is
                           # statistically meaningful.
WARMUP_DISCARD  = 5        # drop the first 5 aircraft of each replication:
                           # the airspace starts EMPTY, so those land almost
                           # unimpeded and would bias the mean downwards.
BASE_SEED       = 20260101 # replication r uses BASE_SEED + r in EVERY
                           # configuration -> common random numbers (CRN).

# Results are written into THIS script's own folder, and every output file
# is tagged with that folder's name (e.g. Poisson_summary.csv inside
# "Poisson/", Van_report.txt inside "Van/"), so files can never be
# confused between studies even if they are later collected together.
OUTDIR      = _THIS_DIR
FILE_PREFIX = os.path.basename(_THIS_DIR)

# Study label printed as the FIRST TITLE LINE of every figure of this study,
# exactly as CASE_TITLE does for the four deterministic case studies.  One
# label drives every figure, so titles can never drift apart from each other.
STUDY_TITLE = ("Ablation Study 1 - Poisson arrival rate  "
               "(base scenario: no wind, equal priority)")


def main():
    cfg = UAVTMSConfig()
    mc.set_study_label(STUDY_TITLE)

    # --- derive capacity, then convert T -> lambda -> rho ------------------
    cap = mc.theoretical_capacity(cfg)
    lambdas = [1.0 / T for T in T_VALUES]
    rhos    = [lam / cap['mu_spread'] for lam in lambdas]

    # combined param values for filenames: e.g. "T75_rho0_75"
    file_param_values = [f"T{T}_rho{rho:.2f}".replace('.','_')
                         for T, rho in zip(T_VALUES, rhos)]

    banner = [
        "=" * 100,
        "MONTE-CARLO ABLATION 1 - ARRIVAL RATE (Poisson)",
        "=" * 100,
        "Base scenario     : NO WIND, ALL EQUAL PRIORITY (alpha = 1)",
        "Arrival process   : homogeneous Poisson, rate lambda = 1/T",
        "Arrival direction : uniform over the 8 outer slots (isotropic)",
        "",
        "DERIVED SYSTEM CAPACITY (from constraints C2/C4/C9, not assumed):",
        f"  pad-limited separation      = {cap['sep_spread']:.4f} s"
        f"  ->  mu = {cap['mu_spread']*60:.4f} aircraft/min",
        f"  funnel-limited separation   = {cap['sep_conc']:.4f} s"
        f"  ->  mu = {cap['mu_conc']*60:.4f} aircraft/min"
        "   (relevant only if traffic concentrates - see study 2)",
        "",
        "LOAD POINTS (swept by mean inter-arrival time T):",
    ]
    for T, lam, rho in zip(T_VALUES, lambdas, rhos):
        banner.append(f"  T = {T:4d} s  ->  lambda = {lam:.6f} /s"
                      f"  = {lam*60:.4f} /min"
                      f"  ->  rho = {rho:.3f}"
                      f"   (expected {lam*HORIZON:5.1f} arrivals per replication)")
    banner += [
        "",
        f"Replications per configuration : {N_REPLICATIONS}",
        f"Horizon per replication        : {HORIZON:.0f} s",
        f"Warm-up aircraft discarded     : {WARMUP_DISCARD}",
        f"Base seed (common random nos.) : {BASE_SEED}",
        "Every replication is constraint-verified (C2/C3/C4/C5/C7/C9).",
    ]
    print("\n".join(banner))
    print()

    # --- build the configuration list --------------------------------------
    configurations = []
    for T, lam, rho in zip(T_VALUES, lambdas, rhos):
        configurations.append({
            'label': f"\u03c1={rho:.2f}, T={T}s",
            'lam': lam,
            'make_sampler': lambda rng: mc.uniform_sector_sampler(cfg, rng),
        })
    labels = [c['label'] for c in configurations]

    T_DEFINITION = "\u03c1 = \u03bb/\u03bc (offered load),  T = mean inter-arrival time [s]"

    # --- run the Monte-Carlo experiment ------------------------------------
    print("Running replications ...")
    results = mc.run_study(cfg, configurations, N_REPLICATIONS, HORIZON,
                           BASE_SEED, WARMUP_DISCARD, label_key='T')

    # --- reports ------------------------------------------------------------
    mc.write_reports(results, labels, OUTDIR, FILE_PREFIX,
                     param_name='T', param_values=T_VALUES,
                     header_lines=banner)

    # --- SANITY CHECK ------------------------------------------------------
    _op = [r['completion'] for lb in labels for r in results[lb]['per_ac']]
    print(f"\n[check] figures plot OPERATIONAL time C = t0 - ETA : "
          f"min={min(_op):.1f}s  mean={sum(_op)/len(_op):.1f}s  max={max(_op):.1f}s")
    print(f"[check] this MUST match the 'operational' column of "
          f"{FILE_PREFIX}_per_aircraft.csv (min ~120 s, not ~0)\n")

    # --- figures ------------------------------------------------------------
    mc.plot_histogram(
        results, labels, 'completion',
        "Histogram of operational time vs inter-arrival time",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_histogram.png"),
        param_definition=T_DEFINITION, xmax=600.0)

    mc.plot_histogram_per_config(
        results, labels, 'completion',
        "Histogram of operational time per inter-arrival time",
        "operational time  C = t0 - ETA  [s]",
        OUTDIR, FILE_PREFIX, param_name='load', param_values=file_param_values,
        xmax=600.0)

    mc.plot_kde(
        results, labels, 'completion',
        "KDE of operational time vs inter-arrival time",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_kde.png"),
        param_definition=T_DEFINITION, xmax=600.0)

    mc.plot_gamma_fit(
        results, labels, 'completion',
        "Gamma-distribution fit of operational time vs inter-arrival time",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_gamma_fit.png"),
        param_definition=T_DEFINITION, xmax=600.0)

    mc.plot_beta_fit(
        results, labels, 'completion',
        "Beta-distribution fit of operational time vs inter-arrival time",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_beta_fit.png"),
        param_definition=T_DEFINITION, xmax=600.0)

    # --- TWO summary plots: one vs T, one vs rho ----------------------------
    mc.plot_summary_vs_parameter(
        results, labels, T_VALUES,
        "mean inter-arrival time  T  [s]",
        "Response of the vertiport to inter-arrival time",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_summary_vs_T.png"),
        metric='completion', ylabel='Operational time [s]',
        legend_loc='upper left')

    mc.plot_summary_vs_parameter(
        results, labels, rhos,
        "offered load  \u03c1 = \u03bb / \u03bc",
        "Response of the vertiport to offered load",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_summary_vs_rho.png"),
        metric='completion', ylabel='Operational time [s]',
        legend_loc='upper left')

    mc.plot_boxplots(
        results, labels,
        "Spread of operational time per inter-arrival time",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_boxplots.png"),
        metric='completion', ylabel='Operational time [s]',
        param_definition=T_DEFINITION)

    # --- COMPUTATION TIME ---------------------------------------------------
    mc.write_computation_time(results, labels, OUTDIR, FILE_PREFIX,
                              param_name='T', param_values=T_VALUES)

    mc.plot_computation_time_boxplot(
        results, labels,
        "Computation time per replication vs inter-arrival time",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_computation_time_boxplots.png"),
        param_definition=T_DEFINITION)

    mc.plot_computation_time_average(
        results, labels, T_VALUES,
        "mean inter-arrival time  T  [s]",
        "Mean computation time vs inter-arrival time",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_computation_time_average_vs_T.png"),
        param_definition=T_DEFINITION)

    mc.plot_computation_time_average(
        results, labels, rhos,
        "offered load  \u03c1 = \u03bb / \u03bc",
        "Mean computation time vs offered load",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_computation_time_average_vs_rho.png"),
        param_definition=T_DEFINITION)

    print(f"\nDone. All outputs written to:\n{OUTDIR}")


if __name__ == "__main__":
    main()