# -*- coding: utf-8 -*-
"""
============================================================================
MONTE-CARLO ABLATION 2 — ARRIVAL DIRECTION  (von Mises, kappa swept)
============================================================================
BASE SCENARIO (held fixed):  NO WIND, ALL EQUAL PRIORITY (alpha = 1)
FACTOR SWEPT:                directional concentration kappa of the arrival
                             bearing (von Mises / circular-normal law)
ARRIVAL RATE:                held FIXED, so any change is attributable to
                             direction alone

----------------------------------------------------------------------------
RESEARCH QUESTION
----------------------------------------------------------------------------
Real vertiports are not fed isotropically: aircraft arrive predominantly
from the direction of the city centre, a corridor, or the prevailing route
structure.  Does the DIRECTIONAL SPREAD of arrivals matter, even when the
total number of arrivals per hour is unchanged?

The answer is not obvious.  With no wind every descent leg to the pad takes
the same 55.90 s regardless of bearing, so a naive analysis would predict
"direction is irrelevant".  That analysis is wrong, and this study shows why.

----------------------------------------------------------------------------
THE MECHANISM BEING PROBED (predicted analytically, then measured)
----------------------------------------------------------------------------
Two different constraints bound the landing rate, and WHICH ONE binds
depends on how concentrated the traffic is:

  * SPREAD traffic - the pad is the bottleneck.  C9 at the pad plus C2 give
        t0_next - t0_prev >= delta^10 = 55.90 s   ->  mu = 1.073 ac/min

  * CONCENTRATED traffic - the funnel becomes the bottleneck.  When every
    aircraft is routed through the SAME inner-ring slot, C9 into that slot
    adds  e2_next >= e1_prev, which chains through C2 to
        t0_next - t0_prev >= delta^21 + h_min,1 = 62.70 s  ->  mu = 0.957 ac/min

So concentrating the arrival bearings should cost roughly 11% of the
vertiport's landing capacity, purely through the incoming-edge exclusivity
constraint - with no change whatsoever in the arrival rate.  At a fixed
offered load this capacity loss must show up as longer queues.  This study
tests that prediction by Monte-Carlo simulation.

----------------------------------------------------------------------------
THE VON MISES DISTRIBUTION (and why it is the right choice)
----------------------------------------------------------------------------
Bearings are CIRCULAR data: 359 degrees and 1 degree are adjacent, so an
ordinary Gaussian is inappropriate (it has no wrap-around and would put mass
outside [0, 360)).  The von Mises law is the standard circular analogue of
the normal distribution:

        pdf(theta)  proportional to  exp( kappa * cos(theta - mu) )

    mu    : mean bearing  (the dominant arrival direction)
    kappa : concentration - the circular analogue of 1/variance
            kappa = 0    -> exactly uniform on the circle (isotropic)
            kappa small  -> broad, mildly preferred direction
            kappa large  -> tight beam; kappa -> infinity puts all arrivals
                            in the single slot nearest mu

Sampled bearings are snapped to the nearest outer-slot centre, which - since
the 8 slots are evenly spaced - is exactly a 45-degree bin per slot and
therefore introduces no bias.

kappa = 0 is included deliberately as an INTERNAL CONTROL: it must reproduce
the isotropic case of ablation study 1 (up to Monte-Carlo error), which
validates the whole sampling chain.

----------------------------------------------------------------------------
WHY THE ARRIVAL RATE IS SET WHERE IT IS
----------------------------------------------------------------------------
lambda must be stable at BOTH ends of the kappa sweep, otherwise the
high-kappa configurations would diverge and their "mean waiting time" would
be a meaningless function of the horizon.  The binding requirement is the
CONCENTRATED capacity (0.957 ac/min), not the spread one:

    rho_concentrated = lambda / mu_conc must stay < 1.

RHO_REF below is defined against mu_conc for exactly this reason, which
guarantees stability across the entire sweep by construction.

----------------------------------------------------------------------------
OUTPUTS (written next to this file)
----------------------------------------------------------------------------
Files are written into this script's own folder and prefixed with that
folder's name (shown below for a folder called "Van"):

  Van_summary.csv          per-configuration table incl. avg_delay_s
  Van_per_aircraft.csv     every aircraft of every replication (raw)
  Van_report.txt           average-delay table, statistics, paired CRN test
  Van_operational_histogram_kappa_0_0.png   ) 6 SEPARATE files, one per
  Van_operational_histogram_kappa_0_5.png   ) kappa value, all sharing
  Van_operational_histogram_kappa_1_0.png   ) IDENTICAL x/y axis limits
  Van_operational_histogram_kappa_2_0.png   ) so they remain directly
  Van_operational_histogram_kappa_4_0.png   ) comparable to one another
  Van_operational_histogram_kappa_8_0.png   )
  Van_operational_kde.png             KDE of operational time C = t0 - ETA,
                                      all kappa values overlaid
  Van_operational_gamma_fit.png       Gamma-distribution fit (method of
                                      moments) of operational time
  Van_operational_beta_fit.png        Beta-distribution fit (method of
                                      moments) of operational time
  Van_summary_vs_kappa.png            mean+CI and p50/p90/p95 vs kappa, one
                                      panel, of operational time
  Van_boxplots.png                    box plot of operational time per
                                      concentration
  Van_direction_histogram.png         sanity check on the sampler itself

Run:  python MC_VonMises_Direction.py
============================================================================
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
# EXPERIMENT CONFIGURATION
# ===========================================================================

# --- base scenario: no wind, equal priority --------------------------------
UAVTMSConfig.WIND_SPEED = 0.0
UAVTMSConfig.WIND_DIRECTION_DEG = 90.0

# --- directional concentrations to sweep -----------------------------------
# 0 = isotropic control; 8 = tight beam (nearly single-slot arrivals).
KAPPA_VALUES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]

# Dominant arrival bearing. 90 deg = North in this model's maths convention
# (0 = East), chosen to coincide with an outer-slot centre so that the
# kappa -> infinity limit is unambiguous (all traffic into S2-N -> S1-N).
MU_DEG = 90.0

# --- load, expressed against the CONCENTRATED capacity (see docstring) -----
RHO_REF = 0.80             # rho vs mu_conc; guarantees stability at every kappa

# --- Monte-Carlo controls --------------------------------------------------
N_REPLICATIONS = 300
HORIZON        = 3600.0
WARMUP_DISCARD = 5
BASE_SEED      = 20260201

# Results are written into THIS script's own folder, and every output file
# is tagged with that folder's name (e.g. Van_summary.csv inside "Van/"),
# so files can never be confused between studies.
OUTDIR      = _THIS_DIR
FILE_PREFIX = os.path.basename(_THIS_DIR)

# Study label printed as the FIRST TITLE LINE of every figure of this study
# (same mechanism as CASE_TITLE in the deterministic case studies).
STUDY_TITLE = ("Ablation Study 2 - von Mises arrival direction  "
               "(base scenario: no wind, equal priority, fixed arrival rate)")


def plot_direction_histogram(cfg, kappas, mu_deg, path, n_draw=20000,
                             seed=12345):
    """
    Sanity check on the SAMPLER ITSELF (independent of the scheduler):
    draw many bearings for each kappa and plot the resulting slot
    frequencies.  This makes the experimental factor visible and verifies
    that kappa = 0 really is uniform (each of the 8 slots ~ 12.5%).
    """
    names = list(cfg.OUTER_SECTORS)
    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.8 / len(kappas)
    cmap = plt.get_cmap('viridis')
    x = np.arange(len(names))

    for i, kap in enumerate(kappas):
        rng = np.random.default_rng(seed + i)
        draw = mc.vonmises_sector_sampler(cfg, rng, mu_deg, kap)
        counts = {s: 0 for s in names}
        for _ in range(n_draw):
            counts[draw()] += 1
        freq = np.array([counts[s] / n_draw for s in names])
        # kappa = 0 IS the uniform case (its own bars already show ~12.5%
        # per slot), so it is labelled directly rather than needing a
        # separate reference line to point that out.
        lbl = f"\u03ba = {kap:g}" + ("  (uniform)" if kap == 0 else "")
        ax.bar(x + i * width - 0.4 + width / 2, freq, width,
               label=lbl, color=cmap(i / max(1, len(kappas) - 1)))

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("outer-ring arrival slot", fontweight='bold')
    ax.set_ylabel("relative frequency of arrivals", fontweight='bold')
    ax.set_title(mc.study_title(
        f"Arrival-direction sampler check: von Mises(mu = {mu_deg:g} deg = North)\n"
        f"\u03ba = 0 (uniform) reproduces the isotropic control; "
        f"large \u03ba concentrates traffic onto one funnel"),
        fontweight='bold')
    # Legend inside the axes, top-right: verified by rendering that no bar
    # (across all 6 kappa values, including kappa=8's tallest bar) enters
    # the legend's region -- North's bars grow tallest as kappa increases,
    # but the legend sits to their right at a y-range the bars don't reach.
    ax.legend(loc='upper right', fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def main():
    cfg = UAVTMSConfig()
    mc.set_study_label(STUDY_TITLE)

    cap = mc.theoretical_capacity(cfg)
    lam = RHO_REF * cap['mu_conc']          # stable even at kappa -> infinity

    banner = [
        "=" * 100,
        "MONTE-CARLO ABLATION 2 - ARRIVAL DIRECTION (von Mises)",
        "=" * 100,
        "Base scenario     : NO WIND, ALL EQUAL PRIORITY (alpha = 1)",
        "Arrival process   : homogeneous Poisson at a FIXED rate",
        "Arrival direction : von Mises(mu, kappa), snapped to nearest slot",
        "",
        "DERIVED SYSTEM CAPACITY (from constraints C2/C4/C9):",
        f"  spread traffic  -> separation {cap['sep_spread']:.4f} s"
        f"  ->  mu = {cap['mu_spread']*60:.4f} aircraft/min   (pad-limited)",
        f"  concentrated    -> separation {cap['sep_conc']:.4f} s"
        f"  ->  mu = {cap['mu_conc']*60:.4f} aircraft/min   (funnel-limited, C9)",
        f"  predicted capacity loss from full concentration : "
        f"{100*(1 - cap['mu_conc']/cap['mu_spread']):.1f} %",
        "",
        "FIXED ARRIVAL RATE (identical in every configuration):",
        f"  lambda = {lam:.6f} /s = 1 aircraft per {1/lam:.1f} s"
        f" = {lam*60:.3f} /min",
        f"  rho against the concentrated capacity = {lam/cap['mu_conc']:.3f}"
        "   (< 1 -> stable at every kappa, by construction)",
        f"  rho against the spread capacity       = {lam/cap['mu_spread']:.3f}",
        f"  expected arrivals per replication     = {lam*HORIZON:.1f}",
        "",
        f"Mean arrival bearing mu        : {MU_DEG:g} deg (North)",
        f"Concentrations kappa swept     : {KAPPA_VALUES}",
        f"Replications per configuration : {N_REPLICATIONS}",
        f"Horizon per replication        : {HORIZON:.0f} s",
        f"Warm-up aircraft discarded     : {WARMUP_DISCARD}",
        f"Base seed (common random nos.) : {BASE_SEED}",
        "Every replication is constraint-verified (C2/C3/C4/C5/C7/C9).",
    ]
    print("\n".join(banner))
    print()

    # --- sampler sanity check (independent of the scheduler) ---------------
    plot_direction_histogram(
        cfg, KAPPA_VALUES, MU_DEG,
        os.path.join(OUTDIR, f"{FILE_PREFIX}_direction_histogram.png"))

    # --- build the configuration list --------------------------------------
    # NOTE: labels use the Greek symbol kappa (kappa), not the spelled-out
    # word, so every figure legend/tick reads as it would in a paper.
    # Default-argument binding (kap=kap) captures the CURRENT kappa in each
    # lambda; without it every closure would silently share the last value.
    configurations = []
    for kap in KAPPA_VALUES:
        lbl = f"\u03ba={kap:g}" + (" (uniform)" if kap == 0 else "")
        configurations.append({
            'label': lbl,
            'lam': lam,                                  # rate held FIXED
            'make_sampler': (lambda rng, kap=kap:
                             mc.vonmises_sector_sampler(cfg, rng, MU_DEG, kap)),
        })
    labels = [c['label'] for c in configurations]

    # --- run the Monte-Carlo experiment ------------------------------------
    print("Running replications ...")
    results = mc.run_study(cfg, configurations, N_REPLICATIONS, HORIZON,
                           BASE_SEED, WARMUP_DISCARD, label_key='kappa')

    # --- reports ------------------------------------------------------------
    mc.write_reports(results, labels, OUTDIR, FILE_PREFIX,
                     param_name='kappa', param_values=KAPPA_VALUES,
                     header_lines=banner)

    # --- figures ------------------------------------------------------------
    # OPERATIONAL TIME is the total in-system time C = t0 - ETA (travel from
    # the outer ring to the pad PLUS any congestion waiting) -- the paper's
    # "Operational Time" column and uam_base's per-aircraft delay.
    #
    # HISTOGRAM: 6 kappa values overlaid on one axes would be cluttered, so
    # EACH kappa value gets its OWN, SEPARATE image file (not one combined
    # multi-panel figure), all sharing IDENTICAL x/y axis limits so the
    # files remain directly comparable to one another.
    # Bins are chosen automatically by Sturges' rule (see base._shared_bin_edges):
    # its bin width exceeds the spacing of the discrete per-sector operational-
    # time floors, so the uncongested pile-ups merge into a smooth, right-skewed
    # (exponential-like) decay instead of showing up as separate mid-spikes.
    # The x-axis is fixed to [floor, 600] s so every file stays comparable.
    mc.plot_histogram_per_config(
        results, labels, 'completion',
        "Histogram of operational time per directional concentration",
        "operational time  C = t0 - ETA  [s]",
        OUTDIR, FILE_PREFIX, param_name='kappa', param_values=KAPPA_VALUES,
        xmax=600.0)

    # KDE curves overlay cleanly even with 6 configurations (smooth lines,
    # unlike histogram bars, do not visually collide the same way).
    mc.plot_kde(
        results, labels, 'completion',
        "KDE of operational time vs directional concentration",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_kde.png"),
        xmax=600.0)

    # Two additional, SEPARATE parametric-fit figures (method of moments,
    # no SciPy -- see base._fit_gamma_moments / _fit_beta_moments), kept
    # apart from the histogram and the KDE so each of the four views can
    # be read on its own.
    mc.plot_gamma_fit(
        results, labels, 'completion',
        "Gamma-distribution fit of operational time vs directional concentration",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_gamma_fit.png"),
        xmax=600.0)

    mc.plot_beta_fit(
        results, labels, 'completion',
        "Beta-distribution fit of operational time vs directional concentration",
        "operational time  C = t0 - ETA  [s]",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_operational_beta_fit.png"),
        xmax=600.0)

    mc.plot_summary_vs_parameter(
        results, labels, KAPPA_VALUES,
        "von Mises concentration  \u03ba   (0 = isotropic)",
        "Effect of directional concentration at constant traffic",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_summary_vs_kappa.png"),
        metric='completion', ylabel='Operational time [s]',
        legend_loc='upper left')

    mc.plot_boxplots(
        results, labels,
        "Spread of operational time per concentration",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_boxplots.png"),
        metric='completion', ylabel='Operational time [s]')

    # --- COMPUTATION TIME ---------------------------------------------------
    KAPPA_DEFINITION = "\u03ba = von Mises concentration  (0 = isotropic)"

    mc.write_computation_time(results, labels, OUTDIR, FILE_PREFIX,
                              param_name='kappa', param_values=KAPPA_VALUES)

    mc.plot_computation_time_boxplot(
        results, labels,
        "Computation time per replication vs directional concentration",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_computation_time_boxplots.png"),
        param_definition=KAPPA_DEFINITION)

    mc.plot_computation_time_average(
        results, labels, KAPPA_VALUES,
        "von Mises concentration  \u03ba   (0 = isotropic)",
        "Mean computation time vs directional concentration",
        os.path.join(OUTDIR, f"{FILE_PREFIX}_computation_time_average.png"),
        param_definition=KAPPA_DEFINITION)

    print(f"\nDone. All outputs written to:\n{OUTDIR}")


if __name__ == "__main__":
    main()