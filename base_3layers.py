# -*- coding: utf-8 -*-
"""
============================================================================
MONTE-CARLO ABLATION ENGINE  (shared by all ablation studies)
============================================================================
This module lives NEXT TO uam_base.py in the "Base" folder and provides the
statistical machinery that both ablation studies reuse:

    MC_Poisson_ArrivalRate.py   -> varies the arrival RATE      (lambda)
    MC_VonMises_Direction.py    -> varies the arrival DIRECTION (kappa)

Keeping this machinery in ONE place is deliberate: the two studies must be
compared against each other, so their metric definitions, estimators and
plotting conventions have to be *identical by construction*, not merely
"the same as far as we remember".  Each study script remains a complete,
independently runnable program.

----------------------------------------------------------------------------
1. WHAT IS MEASURED, AND WHY  (metric definitions)
----------------------------------------------------------------------------
For every aircraft i we record three quantities that satisfy an EXACT
identity, which the code asserts on every single replication:

    COMPLETION TIME   C_i = t0_i - ETA_i
        Total time in the terminal area: from the earliest moment the
        aircraft may enter the outer ring until its wheels touch the pad.
        This is the quantity the paper's objective (Eq. 1) minimises.

    IDEAL TIME        I_i = min over admissible routes j1 of
                            [ h_min,2 + delta^21(j2,j1) + h_min,1 + delta^10(j1) ]
        The unimpeded ("empty airspace") completion time for an aircraft
        entering at outer slot j2: mandatory minimum holds plus the fastest
        admissible descent chain.  It is a LOWER BOUND on C_i that depends
        only on geometry/wind, never on congestion.  Reporting it separates
        "physics" from "congestion".

    WAITING TIME      W_i = C_i - I_i  >= 0
        Everything the aircraft lost to CONTENTION.  It decomposes exactly:
            W_i = (t2_i - ETA_i)          <- deferred entry to the outer ring
                + (h_2 - h_min,2)         <- extra holding at the outer ring
                + (h_1 - h_min,1)         <- extra holding at the inner ring
                + route penalty           <- forced onto a slower funnel path
        The code verifies this decomposition sums to C_i - I_i to 1e-6 on
        every aircraft of every replication (assert_identity=True).

Reporting C, I and W together answers three different questions:
  * C  -> "how long does a flight take?"           (service quality)
  * I  -> "how much of that is unavoidable?"       (design floor)
  * W  -> "how much is congestion?"                (what scheduling can fix)

----------------------------------------------------------------------------
2. STATISTICAL DESIGN  (why the numbers are trustworthy)
----------------------------------------------------------------------------
(a) TWO LEVELS OF AGGREGATION are reported, because they answer different
    questions and are frequently confused in the literature:

      * POOLED PER-AIRCRAFT statistics (mean, variance, percentiles over
        every aircraft of every replication).  This describes the
        DISTRIBUTION experienced by an individual flight - it is what the
        histograms/KDE curves show, and its variance is a property of the
        SYSTEM, not an error bar.

      * PER-REPLICATION-MEAN statistics (mean and variance of the R
        replication averages).  Because replications are i.i.d., this gives
        a legitimate standard error and confidence interval for the MEAN.
        Using the pooled per-aircraft variance for an error bar would be
        wrong: aircraft within one replication are strongly correlated
        (they queue behind each other), so it would understate uncertainty.

(b) COMMON RANDOM NUMBERS (CRN).  Replication r uses seed BASE_SEED + r in
    EVERY configuration of a study.  Configurations therefore see the same
    underlying random stream, which induces positive correlation between
    them and sharply reduces the variance of the *difference* between
    configurations - the quantity an ablation study actually cares about.
    Paired differences are reported alongside the raw means.

(c) WARM-UP TRANSIENT.  A queue started empty is not in steady state: the
    first aircraft land almost unimpeded and bias the mean downwards.  The
    first WARMUP_DISCARD aircraft (by ETA) of each replication are dropped
    before statistics are computed (Welch's procedure, simplified).  The
    value is reported in every output so the choice is auditable.

(d) EVERY replication is CONSTRAINT-VERIFIED.  validate_constraints() runs
    on each sample; any violation aborts the study rather than silently
    polluting the statistics.  A Monte-Carlo mean over infeasible schedules
    would be meaningless.

----------------------------------------------------------------------------
3. STABILITY  (choosing feasible arrival rates - do not skip this)
----------------------------------------------------------------------------
The vertiport is a queueing system; its statistics only converge if the
offered load rho = lambda / mu is < 1.  theoretical_capacity() below derives
mu analytically FROM THE CONSTRAINTS rather than guessing:

  * Pad bottleneck (traffic spread over several inner slots).
        C9 at the pad forces  e1_next >= t0_prev, and C2 gives
        t0_next = e1_next + delta^10  =>  t0_next - t0_prev >= delta^10.
        C4 additionally demands s0.  Hence
            separation_spread = max( max_j1 delta^10(j1), s0 )

  * Funnel bottleneck (traffic concentrated on ONE inner slot).
        C9 into that slot adds  e2_next >= e1_prev, which chains to
            t0_next - t0_prev >= delta^21 + h_min,1
        This is LARGER than the pad bound, so concentrating the arrival
        directions genuinely REDUCES capacity - the effect the von Mises
        study is designed to quantify.

Both bounds are computed at run time from the live configuration, so they
stay correct if the geometry, wind or headways are ever changed.
============================================================================
"""

import os
import io
import csv
import math
import time
import contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")            # headless-safe rendering
import matplotlib.pyplot as plt

import uam_base_3layers as ub
from uam_base_3layers import UAVTMSConfig, Aircraft, ObjectiveDrivenScheduler


# ============================================================================
# STUDY LABEL  —  makes every figure title study-aware
# ============================================================================
# Mirrors the CASE_CONTEXT mechanism of uam_base.py: each ablation script
# sets ONE label, and every figure produced by this module is titled with it.
# Titles can therefore never disagree with each other or with the folder the
# results were written into.
# ============================================================================
STUDY = {"label": ""}


def set_study_label(label):
    """Set the study label printed as the first title line of every figure."""
    STUDY["label"] = str(label or "")


def study_title(sub_title=""):
    """Compose 'study label' + newline + 'chart name'."""
    head = STUDY.get("label", "")
    if head and sub_title:
        return head + "\n" + sub_title
    return head or sub_title


# ============================================================================
# SECTION 1 — SYSTEM CAPACITY (analytical, derived from the constraints)
# ============================================================================

def theoretical_capacity(cfg):
    """
    Derive the minimum achievable inter-landing separation (= 1/capacity)
    directly from constraints C2, C4 and C9.  See section 3 of the module
    docstring for the derivations.

    Returns dict with:
        sep_spread : min seconds between landings when traffic is spread
        sep_conc   : min seconds between landings when all traffic funnels
                     through a single inner-ring slot
        mu_spread, mu_conc : corresponding capacities [aircraft / second]
    """
    d10 = {j1: cfg.get_descent_time_s1_to_pad(j1)[0] for j1 in cfg.INNER_SECTORS}

    # --- pad-limited separation (C9 at pad, plus C4) --------------------
    sep_spread = max(max(d10.values()), cfg.PAD_SEP)

    # --- funnel-limited separation (C9 into one inner slot) -------------
    # For each inner slot, the FASTEST feeding edge gives the best case;
    # the binding separation is delta^21 + h_min,1 (never below sep_spread).
    sep_conc = sep_spread
    for j1 in cfg.INNER_SECTORS:
        feeds = [cfg.get_descent_time_s2_to_s1(j2, j1)[0]
                 for j2 in cfg.OUTER_SECTORS
                 if j1 in cfg.valid_inner_from_outer(j2)]
        if feeds:
            sep_conc = max(sep_conc, min(feeds) + cfg.H_MIN[1])

    return {'sep_spread': sep_spread, 'sep_conc': sep_conc,
            'mu_spread': 1.0 / sep_spread, 'mu_conc': 1.0 / sep_conc}


# ============================================================================
# SECTION 2 — ARRIVAL GENERATION
# ============================================================================

def sample_poisson_stream(lam, horizon, rng):
    """
    Exact realisation of a homogeneous POISSON PROCESS of rate *lam* on
    (0, horizon]: successive inter-arrival gaps are i.i.d. Exponential(lam).

    NOTE (deliberate difference from uam_base's generator, which pins the
    first aircraft at t=0): pinning an arrival at the origin is convenient
    for a demo but biases a Monte-Carlo study, because t=0 is not a typical
    point of a Poisson process.  Here the first arrival is itself
    Exponential, so the stream is a statistically correct sample path.
    """
    times, t = [], 0.0
    while True:
        t += rng.exponential(1.0 / lam)
        if t >= horizon:
            return times
        times.append(t)


def uniform_sector_sampler(cfg, rng):
    """Directions uniform over the outermost ring (the isotropic baseline).
    In 3-layer mode, samples S3 sectors; in 2-layer mode, S2 sectors."""
    if cfg.NUM_RINGS >= 3:
        sectors = list(cfg.S3_SECTORS)
    else:
        sectors = list(cfg.OUTER_SECTORS)
    return lambda: sectors[int(rng.integers(len(sectors)))]


def vonmises_sector_sampler(cfg, rng, mu_deg, kappa):
    """
    Directions drawn from a VON MISES (circular normal) distribution and
    snapped to the nearest outer-ring slot centre.

        pdf(theta) proportional to exp( kappa * cos(theta - mu) )

    kappa = 0    -> uniform on the circle (isotropic; identical in law to
                    uniform_sector_sampler, which is a useful cross-check)
    kappa larger -> arrivals concentrate around bearing mu_deg
    kappa -> inf -> all arrivals from the single slot nearest mu_deg

    Snapping to the NEAREST centre is exactly a 45-degree-wide bin per slot
    (the outer ring has 8 evenly spaced slots), so no bias is introduced.
    """
    names = list(cfg.OUTER_SECTORS)
    ang = np.array([cfg.OUTER_ANGLES[s] for s in names], dtype=float)
    mu_rad = math.radians(mu_deg)

    def draw():
        th = math.degrees(rng.vonmises(mu_rad, kappa))      # in (-180, 180]
        d = np.abs((ang - th + 180.0) % 360.0 - 180.0)      # circular distance
        return names[int(np.argmin(d))]

    return draw


# ============================================================================
# SECTION 3 — PER-AIRCRAFT METRICS
# ============================================================================

def ideal_completion_time(cfg, entry_sector):
    """
    Unimpeded (empty-airspace) completion time for an aircraft entering at
    the outermost ring: minimum holds plus the fastest admissible descent
    chain.  This is a strict lower bound on the realised completion time.

    2-layer: entry at S2 slot j2, chain S2→S1→Pad.
    3-layer: entry at S3 slot j3, chain S3→S2→S1→Pad.
    """
    best = math.inf
    if cfg.NUM_RINGS >= 3:
        j3 = entry_sector
        for j2 in cfg.valid_s2_from_s3(j3):
            d32 = cfg.get_descent_time_s3_to_s2(j3, j2)[0]
            for j1 in cfg.valid_inner_from_outer(j2):
                d21 = cfg.get_descent_time_s2_to_s1(j2, j1)[0]
                d10 = cfg.get_descent_time_s1_to_pad(j1)[0]
                best = min(best, cfg.H_MIN[3] + d32 + cfg.H_MIN[2] + d21
                           + cfg.H_MIN[1] + d10)
    else:
        j2 = entry_sector
        for j1 in cfg.valid_inner_from_outer(j2):
            d21 = cfg.get_descent_time_s2_to_s1(j2, j1)[0]
            d10 = cfg.get_descent_time_s1_to_pad(j1)[0]
            best = min(best, cfg.H_MIN[2] + d21 + cfg.H_MIN[1] + d10)
    return best


def extract_metrics(cfg, aircraft, assert_identity=True):
    """
    Convert a solved schedule into per-aircraft metric records.

    Returns list of dicts with completion / ideal / waiting plus the exact
    waiting decomposition (entry deferral, outer hold, inner hold, route
    penalty).  The decomposition is asserted to reproduce C - I exactly,
    which is a strong end-to-end check that the schedule, the metric code
    and the constraint model all agree.
    """
    out = []
    for a in aircraft:
        if a.t0 is None:
            continue                      # unscheduled (should not happen)
        if cfg.NUM_RINGS >= 3 and a.s3 is not None:
            entry = a.preferred_s3 or a.s3
        else:
            entry = a.preferred_s2 or a.s2
        C = a.t0 - a.eta                                  # completion time
        I = ideal_completion_time(cfg, entry)             # ideal (lower bound)
        W = C - I                                         # total waiting

        if cfg.NUM_RINGS >= 3 and a.t3 is not None:
            d32_f = a.descent_time_s3_s2
            d21_f = a.descent_time_s2_s1
            d10_f = a.descent_time_s1_pad
            best_transit = min(
                cfg.get_descent_time_s3_to_s2(entry, j2)[0]
                + cfg.get_descent_time_s2_to_s1(j2, j1)[0]
                + cfg.get_descent_time_s1_to_pad(j1)[0]
                for j2 in cfg.valid_s2_from_s3(entry)
                for j1 in cfg.valid_inner_from_outer(j2))

            rec = {
                'id': a.id, 'eta': a.eta, 's3': a.s3, 's2': a.s2, 's1': a.s1,
                'entry_sector': entry,
                'completion': C, 'ideal': I, 'waiting': W,
                'w_entry_defer': a.t3 - a.eta,
                'w_hold_s3': a.h_actual_3 - cfg.H_MIN[3],
                'w_hold_outer': a.h_actual_2 - cfg.H_MIN[2],
                'w_hold_inner': a.h_actual_1 - cfg.H_MIN[1],
                'w_route_penalty': (d32_f + d21_f + d10_f) - best_transit,
            }
        else:
            d21_f = a.descent_time_s2_s1
            d10_f = a.descent_time_s1_pad
            best_transit = min(
                cfg.get_descent_time_s2_to_s1(entry, j1)[0]
                + cfg.get_descent_time_s1_to_pad(j1)[0]
                for j1 in cfg.valid_inner_from_outer(entry))

            rec = {
                'id': a.id, 'eta': a.eta, 's2': a.s2, 's1': a.s1,
                'entry_sector': entry,
                'completion': C, 'ideal': I, 'waiting': W,
                'w_entry_defer': a.t2 - a.eta,
                'w_hold_outer': a.h_actual_2 - cfg.H_MIN[2],
                'w_hold_inner': a.h_actual_1 - cfg.H_MIN[1],
                'w_route_penalty': (d21_f + d10_f) - best_transit,
            }

        if assert_identity:
            if cfg.NUM_RINGS >= 3 and a.t3 is not None:
                parts = (rec['w_entry_defer'] + rec['w_hold_s3']
                         + rec['w_hold_outer'] + rec['w_hold_inner']
                         + rec['w_route_penalty'])
            else:
                parts = (rec['w_entry_defer'] + rec['w_hold_outer']
                         + rec['w_hold_inner'] + rec['w_route_penalty'])
            assert abs(parts - W) < 1e-6, (
                f"UAV-{a.id}: waiting decomposition {parts:.6f} != C-I {W:.6f}")
            assert W > -1e-6, f"UAV-{a.id}: negative waiting {W:.6f}"
        out.append(rec)
    return out


# ============================================================================
# SECTION 4 — ONE REPLICATION
# ============================================================================

def run_replication(cfg, lam, horizon, sector_draw, rng,
                    warmup_discard=0, validate=True):
    """
    Generate ONE random arrival stream, schedule it, verify it and return
    the per-aircraft metrics (after discarding the warm-up transient).

    The scheduler is deliberately driven through _schedule_all_physics_based()
    rather than run(): run() prints a multi-page report per call, which for
    thousands of replications would dominate the runtime.  Correctness is
    NOT sacrificed - validate_constraints() is still executed on every
    replication when validate=True.
    """
    times = sample_poisson_stream(lam, horizon, rng)
    if len(times) <= warmup_discard:
        return None, 0                       # too few arrivals to measure

    if cfg.NUM_RINGS >= 3:
        fleet = [Aircraft(k + 1, t, 1.0, preferred_s3=sector_draw())
                 for k, t in enumerate(times)]
    else:
        fleet = [Aircraft(k + 1, t, 1.0, preferred_s2=sector_draw())
                 for k, t in enumerate(times)]           # equal priority: alpha=1

    sched = ObjectiveDrivenScheduler(fleet, cfg)
    with contextlib.redirect_stdout(io.StringIO()):  # silence the verbose log
        sched._schedule_all_physics_based()
        ok = sched.validate_constraints(verbose=False) if validate else True
    if not ok:
        # Re-run validation with verbose=True to print the exact violation
        print("\n[DIAGNOSTIC] Constraint violation detected — re-running validation:")
        sched.validate_constraints(verbose=True)
        print(f"[DIAGNOSTIC] violations: {sched.violations}")
        raise RuntimeError("Constraint violation inside a Monte-Carlo "
                           "replication - statistics would be meaningless.")

    recs = extract_metrics(cfg, fleet)
    recs.sort(key=lambda r: r['eta'])
    return recs[warmup_discard:], len(fleet)        # drop warm-up transient


# ============================================================================
# SECTION 5 — STUDY DRIVER
# ============================================================================

def run_study(cfg, configurations, n_rep, horizon, base_seed,
              warmup_discard, label_key, progress_every=50):
    """
    Execute the full ablation: every configuration x every replication.

    configurations : list of dicts, each with
                        'label'  : short label used in tables/plots
                        'lam'    : arrival rate for this configuration
                        'make_sampler(rng)' : builds the direction sampler
    label_key      : name of the swept parameter (for tables/plots)

    COMMON RANDOM NUMBERS: replication r uses seed base_seed + r in EVERY
    configuration, so configurations are compared on matched random input.

    Returns {label: {'per_ac': [...], 'rep_means': {...}, 'cfg': cfg_dict}}
    """
    results = {}
    for c in configurations:
        per_ac, rep_mean_C, rep_mean_W, rep_mean_I, counts = [], [], [], [], []
        comp_times = []                                     # wall-clock, per rep
        for r in range(n_rep):
            rng = np.random.default_rng(base_seed + r)      # <- CRN
            t_start = time.perf_counter()                   # measure the
            recs, n_gen = run_replication(                  # scheduling+verify
                cfg, c['lam'], horizon, c['make_sampler'](rng), rng,
                warmup_discard=warmup_discard)
            dt = time.perf_counter() - t_start
            if not recs:
                continue
            per_ac.extend(recs)
            rep_mean_C.append(np.mean([x['completion'] for x in recs]))
            rep_mean_W.append(np.mean([x['waiting'] for x in recs]))
            rep_mean_I.append(np.mean([x['ideal'] for x in recs]))
            counts.append(n_gen)
            comp_times.append(dt)                           # only counted reps
            if progress_every and (r + 1) % progress_every == 0:
                print(f"    [{c['label']}] replication {r+1}/{n_rep}")
        results[c['label']] = {
            'cfg': c,
            'per_ac': per_ac,
            'rep_means': {'completion': np.array(rep_mean_C),
                          'waiting': np.array(rep_mean_W),
                          'ideal': np.array(rep_mean_I)},
            'n_aircraft_per_rep': np.array(counts, dtype=float),
            'comp_times': np.array(comp_times, dtype=float),   # seconds / rep
        }
        print(f"  [{c['label']}] done: {len(per_ac)} aircraft over "
              f"{len(rep_mean_C)} replications")
    return results


# ============================================================================
# SECTION 6 — STATISTICS
# ============================================================================

def describe(sample):
    """Pooled descriptive statistics of a per-aircraft sample."""
    x = np.asarray(sample, dtype=float)
    return {'n': x.size, 'mean': x.mean(), 'var': x.var(ddof=1),
            'std': x.std(ddof=1), 'min': x.min(), 'max': x.max(),
            'p50': np.percentile(x, 50), 'p90': np.percentile(x, 90),
            'p95': np.percentile(x, 95)}


def mean_ci(rep_means, conf=0.95):
    """
    Confidence interval for the MEAN, built from the i.i.d. replication
    means (never from the correlated per-aircraft pool - see docstring 2a).
    Normal quantile is adequate because n_rep is large (>= 30).
    """
    x = np.asarray(rep_means, dtype=float)
    n = x.size
    if n < 2:
        return {'mean': float(x.mean()) if n else math.nan,
                'se': math.nan, 'lo': math.nan, 'hi': math.nan, 'n_rep': n}
    z = 1.959963985 if conf == 0.95 else 2.575829304
    se = x.std(ddof=1) / math.sqrt(n)
    return {'mean': x.mean(), 'se': se, 'lo': x.mean() - z * se,
            'hi': x.mean() + z * se, 'n_rep': n,
            'var_of_rep_means': x.var(ddof=1)}


def paired_difference(results, labels, metric='completion'):
    """
    CRN-paired difference against the FIRST label (the reference config).
    Because replications are matched, the paired standard error is usually
    far smaller than the unpaired one - this is the payoff of using CRN.
    """
    ref = results[labels[0]]['rep_means'][metric]
    rows = []
    for lb in labels[1:]:
        cur = results[lb]['rep_means'][metric]
        n = min(len(ref), len(cur))
        d = cur[:n] - ref[:n]
        se = d.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
        rows.append({'label': lb, 'delta_mean': d.mean(), 'se': se,
                     'lo': d.mean() - 1.959963985 * se,
                     'hi': d.mean() + 1.959963985 * se, 'n_pairs': n})
    return rows


# ============================================================================
# SECTION 7 — PLOTS
# ============================================================================

def _gaussian_kde(x, grid, reflect=False):
    """
    Minimal Gaussian kernel density estimate with Silverman's rule-of-thumb
    bandwidth (implemented locally so the study has no SciPy dependency).
    Robust bandwidth uses min(std, IQR/1.349) to avoid over-smoothing the
    heavy right tail that queueing delays always have.

    reflect : if True, apply the standard boundary-reflection correction at
        x = 0 (mirror the data across the origin),
            f_hat(x) = (1/nh) * sum_i [ K((x-x_i)/h) + K((x+x_i)/h) ],  x >= 0
        This removes the spurious dip a plain KDE shows at a hard lower
        boundary, so a positive, right-skewed sample (like operational time
        conditional on being > 0) is rendered as the smooth, monotonically
        decaying curve it actually is instead of being bent down to zero at
        the left edge.  Mass is conserved: the estimate integrates to 1 on
        [0, inf).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return np.zeros_like(grid)
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    a = min(sd, iqr / 1.349) if iqr > 0 else sd
    bw = 0.9 * a * n ** (-0.2)
    if not np.isfinite(bw) or bw <= 0:
        bw = max(sd, 1e-3)
    norm = n * bw * math.sqrt(2 * math.pi)
    z = (grid[:, None] - x[None, :]) / bw
    dens = np.exp(-0.5 * z * z).sum(axis=1) / norm
    if reflect:
        z2 = (grid[:, None] + x[None, :]) / bw
        dens = dens + np.exp(-0.5 * z2 * z2).sum(axis=1) / norm
        dens = np.where(grid >= 0.0, dens, 0.0)
    return dens


def _floor_decompose(x, tol=1e-6):
    """
    Decompose a lower-bounded sample about its floor, for fitting continuous
    laws to a quantity that cannot go below a hard minimum.

    Operational (in-system) time  C = t0 - ETA  is bounded BELOW by the
    unimpeded path time (the fastest an aircraft could possibly traverse the
    terminal area with no congestion) -- roughly 110-130 s here, never 0.  A
    large fraction of aircraft sit exactly at that floor (they met no
    congestion), forming a concentration of mass at the boundary, with a
    continuous, right-skewed tail above it.

    Fitting a continuous density to the RAW values has two defects:
      * a Gamma/Beta whose support starts at 0 puts spurious probability in
        the empty region below the floor; and
      * if the boundary concentration is treated as ordinary data the
        method-of-moments shape parameter can collapse below 1, giving a
        density that diverges at the origin (the old spike-then-flat-line
        artefact).
    The textbook remedy for a variable with a known/estimated floor is a
    LOCATION SHIFT: fit the continuous part to  (x - x0), whose support then
    correctly begins at the floor x0.  This function returns

        x0  : the floor (the sample minimum -- here a stable physical bound,
              hit exactly by many aircraft, not a fragile outlier)
        pos : the strictly positive shifted values  (x - x0 > tol)
        p0  : the mass sitting exactly at the floor, in [0, 1]

    so callers fit the continuous law g to `pos`, weight it by (1 - p0), and
    plot it shifted back by x0:
        f(x) = p0 * delta(x - x0) + (1 - p0) * g(x - x0).
    Waiting time W = C - ideal is the special case x0 = 0, so the same code
    serves both metrics.  tol is a pure numerical-zero threshold (1e-6),
    not a tuned constant.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return 0.0, x, 0.0
    x0 = float(x.min())
    shifted = x - x0
    pos = shifted[shifted > tol]
    p0 = 1.0 - pos.size / n
    return x0, pos, p0


def _continuous_scale(full_samples, lo, hi, nbins=40):
    """
    A robust upper y-limit for a continuous-density overlay that must ignore
    the concentration of mass at the lower boundary.  It is the tallest
    density-normalised histogram bar OTHER than the first (boundary) bar,
    taken over every configuration and computed from the FULL sample so it
    is on the same (1 - p0) * g scale as the plotted mixture curves.  This
    ties the y-range of the KDE/Gamma/Beta figures to the informative body/
    tail of the data instead of to a boundary spike, without hard-coding any
    limit.
    """
    if hi is None or lo is None or not np.isfinite(hi) or hi <= lo:
        return None
    edges = np.linspace(lo, hi, nbins + 1)
    ymax = 0.0
    for x in full_samples:
        x = np.asarray(x, dtype=float)
        if x.size == 0:
            continue
        dens, _ = np.histogram(x, bins=edges, density=True)
        if dens.size > 1:
            ymax = max(ymax, float(dens[1:].max()))   # skip the boundary bin
    return ymax * 1.15 if ymax > 0 else None


def _shared_bin_edges(pooled, lo, hi, bins='sturges'):
    """
    Common histogram bin edges over [lo, hi], computed ONCE from the pooled
    sample so every configuration is binned identically (and therefore stays
    directly comparable).

    Operational time C = t0 - ETA = ideal(sector) + waiting has a set of
    DISCRETE floors -- one per entry sector (e.g. 128.6, 142.3, 178.2, ... s)
    -- on which the uncongested aircraft pile up exactly.  A histogram whose
    bin width is SMALLER than the spacing between those floors resolves each
    pile-up as its own bar, producing the spurious mid-spikes.  The remedy is
    a bin width at least as large as that spacing, which averages the atoms
    into the smooth floor-cluster-plus-tail envelope.

    The default `bins='sturges'` (Sturges' rule, k = ceil(log2 n) + 1) is the
    standard data-driven bin-count rule whose width empirically exceeds the
    sector-floor spacing here, so it merges the atoms and reveals the smooth,
    right-skewed decay -- WITHOUT hard-coding a bin count (it depends only on
    the sample size).  `bins` may instead be any integer (explicit count) or
    any rule string accepted by numpy.histogram_bin_edges; whatever is passed
    is applied to the data actually shown, i.e. restricted to [lo, hi].
    """
    d = np.asarray(pooled, dtype=float)
    d = d[(d >= lo) & (d <= hi)]
    if d.size < 2 or not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.linspace(lo, hi, 11)
    return np.histogram_bin_edges(d, bins=bins, range=(lo, hi))


def plot_histogram(results, labels, metric, title, xlabel, path,
                   colors=None, param_definition=None, xmax=None, bins='sturges'):
    """
    Histogram-ONLY comparison across configurations (one overlaid,
    semi-transparent histogram per configuration, no KDE curve, no CDF).

    Kept deliberately separate from plot_kde(): overlaying both a
    histogram (bars) and a smoothed curve on the SAME axes for several
    configurations at once is what made the previous combined figure hard
    to read.  A pure histogram answers "what does the raw, binned sample
    look like?" without the extra visual layer of a fitted curve.

    param_definition : optional one-line formula (e.g. "rho = lambda / mu")
                       shown as a subtitle under the main title.
    xmax : if given, the fixed upper edge of the x-axis (and of the binning
           range).  Passing a common value across studies makes the figures
           directly comparable; None keeps the data-driven 99.8th percentile.
    bins : bin-count rule string (default 'sturges', which smooths away the
           discrete sector-floor spikes -- see _shared_bin_edges) or an
           explicit integer count.
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cmap = plt.get_cmap('viridis')
    colors = colors or [cmap(i / max(1, len(labels) - 1)) for i in range(len(labels))]

    allx = np.concatenate([[r[metric] for r in results[lb]['per_ac']]
                           for lb in labels])
    hi = xmax if xmax is not None else np.percentile(allx, 99.8)
    edges = _shared_bin_edges(allx, 0.0, hi, bins)   # identical bins for all

    for lb, col in zip(labels, colors):
        x = np.array([r[metric] for r in results[lb]['per_ac']], dtype=float)
        ax.hist(x, bins=edges, density=True, alpha=0.45,
                color=col, edgecolor='black', linewidth=0.4,
                label=f"{lb}  (mean={x.mean():.1f}s)")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, None)

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel("probability density", fontweight='bold')
    full_title = "Histogram" + (f"\n({param_definition})" if param_definition else "")
    ax.set_title(full_title, fontweight='bold')
    ax.grid(alpha=0.3)
    # Legend INSIDE the axes, top-right: histograms are densest near the
    # left (short times are most frequent) and decay toward the right, so
    # the top-right corner is reliably the emptiest part of the plot.
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.95)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def plot_kde(results, labels, metric, title, xlabel, path,
            colors=None, param_definition=None, xmax=None):
    """
    KDE-ONLY comparison across configurations (smoothed density curves,
    no histogram bars, no CDF).  See plot_histogram() for why the two are
    kept as separate figures rather than overlaid.

    Operational time is bounded below by the unimpeded path time (its floor
    x0, never 0) with a concentration of mass there plus a continuous, right-
    skewed tail above it -- see _floor_decompose.  The KDE is therefore
    estimated on the CONTINUOUS part only (the shifted values above the
    floor), with boundary reflection at the floor, and weighted by (1 - p0)
    so the plotted curve is the continuous component of the mixture density.
    This renders the smooth right-skewed decay the data actually has instead
    of a spike or a boundary dip.

    xmax : optional fixed upper edge of the x-axis (common across studies).
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cmap = plt.get_cmap('viridis')
    colors = colors or [cmap(i / max(1, len(labels) - 1)) for i in range(len(labels))]

    samples = [np.array([r[metric] for r in results[lb]['per_ac']], dtype=float)
               for lb in labels]
    allx = np.concatenate(samples)
    lo = np.percentile(allx, 0.2)
    hi = xmax if xmax is not None else np.percentile(allx, 99.8)
    grid = np.linspace(lo, hi, 512)

    for x, lb, col in zip(samples, labels, colors):
        x0, pos, p0 = _floor_decompose(x)
        if pos.size < 2:
            continue
        dens = (1.0 - p0) * _gaussian_kde(pos, grid - x0, reflect=True)
        ax.plot(grid, dens, lw=2.3, color=col,
                label=f"{lb}  (mean={x.mean():.1f}s, sd={x.std(ddof=1):.1f}s)")
        ax.fill_between(grid, 0, dens, color=col, alpha=0.08)

    ymax = _continuous_scale(samples, lo, hi)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.set_xlim(lo, hi)

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel("probability density", fontweight='bold')
    full_title = "Kernel density estimate (KDE)" + (
        f"\n({param_definition})" if param_definition else "")
    ax.set_title(full_title, fontweight='bold')
    ax.grid(alpha=0.3)
    # KDE curves for right-skewed delay data peak near the left and decay
    # to (near) zero on the right, leaving the top-right corner empty.
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.95)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def _fit_gamma_moments(x):
    """
    Method-of-moments fit of a Gamma(k, theta) distribution to sample *x*.

        mean  = k * theta
        var   = k * theta^2
        =>    theta = var / mean ,   k = mean / theta = mean^2 / var

    Method of moments (rather than MLE) is used deliberately: it is a
    closed-form estimator (no iterative optimizer / no SciPy dependency),
    which keeps this module self-contained and its fitted parameters
    exactly reproducible from the two sample moments alone.

    CAVEAT (documented, not hidden): operational/waiting time in this
    model has a genuine point mass at exactly zero (many aircraft incur
    NO congestion at all), whereas the Gamma law is purely continuous on
    (0, inf).  No continuous distribution can represent that atom
    exactly, so the fit shown is the best continuous approximation to the
    overall shape, not a claim that Gamma is the "true" generating law.

    Returns (k, theta); (nan, nan) if the sample has near-zero variance
    (fit undefined) so callers can skip plotting a degenerate curve.
    """
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    var = x.var(ddof=1)
    if not np.isfinite(var) or var <= 1e-9 or mean <= 1e-9:
        return float('nan'), float('nan')
    theta = var / mean
    k = mean / theta
    return k, theta


def _gamma_pdf(grid, k, theta):
    """
    Gamma(k, theta) PDF evaluated on *grid*, computed in log-space via
    math.lgamma (standard library, no SciPy) for numerical stability at
    the large k that heavy-tailed congested configurations can produce.
    """
    if not (np.isfinite(k) and np.isfinite(theta)) or k <= 0 or theta <= 0:
        return np.zeros_like(grid)
    out = np.zeros_like(grid, dtype=float)
    pos = grid > 0
    xp = grid[pos]
    log_pdf = ((k - 1) * np.log(xp) - xp / theta
              - k * math.log(theta) - math.lgamma(k))
    out[pos] = np.exp(log_pdf)
    return out


def _fit_beta_moments(x):
    """
    Method-of-moments fit of a Beta(a, b) distribution to sample *x*.

    Beta has support [0, 1], so *x* is first min-max normalised to
    y = (x - xmin) / (xmax - xmin) in [0, 1]; (a, b) are then fit to y:

        mean_y = a / (a+b)
        var_y  = a*b / [ (a+b)^2 (a+b+1) ]
        =>  t = mean_y*(1-mean_y)/var_y - 1  (must be > 0 for a valid fit)
            a = mean_y * t ,  b = (1-mean_y) * t

    Returns (a, b, xmin, xmax); (nan, nan, xmin, xmax) if the moments do
    not admit a valid Beta fit (t <= 0), which happens when the sample is
    more spread out than any Beta distribution can produce -- reported
    rather than silently forcing an invalid fit.
    """
    x = np.asarray(x, dtype=float)
    xmin, xmax = x.min(), x.max()
    if xmax - xmin <= 1e-9:
        return float('nan'), float('nan'), xmin, xmax
    y = (x - xmin) / (xmax - xmin)
    mean_y, var_y = y.mean(), y.var(ddof=1)
    if not np.isfinite(var_y) or var_y <= 1e-9:
        return float('nan'), float('nan'), xmin, xmax
    t = mean_y * (1 - mean_y) / var_y - 1
    if t <= 0:
        return float('nan'), float('nan'), xmin, xmax
    a = mean_y * t
    b = (1 - mean_y) * t
    return a, b, xmin, xmax


def _beta_pdf_rescaled(grid, a, b, xmin, xmax):
    """
    Beta(a, b) PDF, fit on the [0,1]-normalised sample, evaluated back on
    the ORIGINAL (seconds) scale via the change-of-variables Jacobian
    1 / (xmax - xmin), so its area still integrates to 1 in real units and
    it is directly comparable to the histogram/KDE/Gamma curves.
    """
    span = xmax - xmin
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0 or span <= 1e-9:
        return np.zeros_like(grid)
    y = (grid - xmin) / span
    out = np.zeros_like(grid, dtype=float)
    inside = (y > 0) & (y < 1)
    yp = y[inside]
    log_pdf = ((a - 1) * np.log(yp) + (b - 1) * np.log(1 - yp)
              - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))
    out[inside] = np.exp(log_pdf) / span
    return out


def plot_gamma_fit(results, labels, metric, title, xlabel, path,
                   colors=None, param_definition=None, xmax=None):
    """
    Gamma-distribution FIT comparison across configurations: one fitted
    Gamma(k, theta) curve per configuration (method of moments -- see
    _fit_gamma_moments), no histogram bars, no KDE, no CDF.  Kept as its
    own figure so a reader can judge how well a Gamma law describes each
    configuration's operational-time distribution without any other
    layer competing for attention on the same axes.
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cmap = plt.get_cmap('viridis')
    colors = colors or [cmap(i / max(1, len(labels) - 1)) for i in range(len(labels))]

    samples = [np.array([r[metric] for r in results[lb]['per_ac']], dtype=float)
               for lb in labels]
    allx = np.concatenate(samples)
    lo = np.percentile(allx, 0.2)
    hi = xmax if xmax is not None else np.percentile(allx, 99.8)
    grid = np.linspace(lo, hi, 512)

    # The Gamma law is fit with a LOCATION SHIFT to the unimpeded floor x0
    # (fit to x - x0) and weighted by (1 - p0) -- see _floor_decompose.  This
    # makes the fitted support begin at the physical minimum operational time
    # instead of at 0 (no spurious mass below the floor), and prevents the
    # boundary concentration from driving the shape parameter below 1.
    for x, lb, col in zip(samples, labels, colors):
        x0, pos, p0 = _floor_decompose(x)
        if pos.size < 2:
            continue
        k, theta = _fit_gamma_moments(pos)
        if not np.isfinite(k):
            continue                       # degenerate sample; skip curve
        pdf = (1.0 - p0) * _gamma_pdf(grid - x0, k, theta)
        ax.plot(grid, pdf, lw=2.3, color=col,
               label=f"{lb}  (k={k:.2f}, \u03b8={theta:.1f}s, floor={x0:.0f}s)")
        ax.fill_between(grid, 0, pdf, color=col, alpha=0.08)

    ymax = _continuous_scale(samples, lo, hi)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.set_xlim(lo, hi)

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel("probability density", fontweight='bold')
    full_title = ("Gamma distribution fit (method of moments, shifted to floor)"
                 + (f"\n({param_definition})" if param_definition else ""))
    ax.set_title(full_title, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.95)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def plot_beta_fit(results, labels, metric, title, xlabel, path,
                  colors=None, param_definition=None, xmax=None):
    """
    Beta-distribution FIT comparison across configurations: one fitted
    Beta(a, b) curve per configuration (method of moments on the
    min-max-normalised sample, rescaled back to seconds -- see
    _fit_beta_moments / _beta_pdf_rescaled), no histogram bars, no KDE,
    no CDF.  Its own figure for the same reason as plot_gamma_fit().
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cmap = plt.get_cmap('viridis')
    colors = colors or [cmap(i / max(1, len(labels) - 1)) for i in range(len(labels))]

    samples = [np.array([r[metric] for r in results[lb]['per_ac']], dtype=float)
               for lb in labels]
    allx = np.concatenate(samples)
    lo = np.percentile(allx, 0.2)
    hi = xmax if xmax is not None else np.percentile(allx, 99.8)
    grid = np.linspace(lo, hi, 512)

    # As with the Gamma fit, the Beta law is fit with a location shift to the
    # unimpeded floor x0 (fit to x - x0) and weighted by (1 - p0), so the
    # boundary concentration does not push the shape parameter a below 1
    # (density diverging at the boundary) -- see _floor_decompose.
    for x, lb, col in zip(samples, labels, colors):
        x0, pos, p0 = _floor_decompose(x)
        if pos.size < 2:
            continue
        a, b, bmin, bmax = _fit_beta_moments(pos)
        if not np.isfinite(a):
            continue                       # no valid Beta fit; skip curve
        pdf = (1.0 - p0) * _beta_pdf_rescaled(grid - x0, a, b, bmin, bmax)
        ax.plot(grid, pdf, lw=2.3, color=col,
               label=f"{lb}  (a={a:.2f}, b={b:.2f}, floor={x0:.0f}s)")
        ax.fill_between(grid, 0, pdf, color=col, alpha=0.08)

    ymax = _continuous_scale(samples, lo, hi)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.set_xlim(lo, hi)

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel("probability density", fontweight='bold')
    full_title = ("Beta distribution fit (method of moments, "
                  "shifted to floor, min-max normalised)"
                 + (f"\n({param_definition})" if param_definition else ""))
    ax.set_title(full_title, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.95)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def plot_histogram_per_config(results, labels, metric, title, xlabel,
                              outdir, file_prefix, param_name,
                              param_values, colors=None, xmax=None,
                              bins='sturges'):
    """
    ONE SEPARATE histogram FILE per configuration (e.g. 6 separate PNGs
    for 6 kappa values), rather than one combined multi-panel image --
    so each configuration's result is its own standalone figure.

    Every file shares IDENTICAL x- and y-axis limits AND identical bin edges
    (computed once, up front, from the pooled sample across ALL
    configurations), so the files remain directly, visually comparable to
    one another even though each is saved separately.

    bins : bin-count rule string (default 'sturges') or explicit integer --
           see _shared_bin_edges.  The Sturges default makes the bin width
           exceed the discrete sector-floor spacing, so the uncongested
           pile-ups merge into a smooth right-skewed decay instead of
           appearing as separate mid-spikes.

    Returns the list of file paths written, in the same order as *labels*.
    """
    n = len(labels)
    cmap = plt.get_cmap('viridis')
    colors = colors or [cmap(i / max(1, n - 1)) for i in range(n)]

    # --- uniform axis limits + shared bin edges, computed ONCE up front ---
    allx = np.concatenate([[r[metric] for r in results[lb]['per_ac']]
                           for lb in labels])
    xhi = xmax if xmax is not None else np.percentile(allx, 99.8)
    bin_edges = _shared_bin_edges(allx, 0.0, xhi, bins)
    panel_data = []
    ymax = 0.0
    for lb in labels:
        x = np.array([r[metric] for r in results[lb]['per_ac']], dtype=float)
        counts, _ = np.histogram(x, bins=bin_edges, density=True)
        ymax = max(ymax, counts.max() if counts.size else 0.0)
        panel_data.append(x)
    ymax *= 1.08

    written = []
    for lb, pv, x, col in zip(labels, param_values, panel_data, colors):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(x, bins=bin_edges, density=True, color=col, alpha=0.75,
               edgecolor='black', linewidth=0.5)
        ax.set_xlim(0, xhi)
        ax.set_ylim(0, ymax)
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel("probability density", fontweight='bold')
        ax.set_title(f"{lb}   (mean={x.mean():.1f}s, n={x.size})",
                    fontweight='bold')
        ax.grid(alpha=0.3)
        fig.suptitle(study_title(title), fontsize=12, fontweight='bold')
        fig.tight_layout()

        safe_pv = str(pv).replace('.', '_')
        fpath = os.path.join(outdir, f"{file_prefix}_{param_name}_{safe_pv}.png")
        fig.savefig(fpath, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print("Saved:", fpath)
        written.append(fpath)
    return written


def plot_summary_vs_parameter(results, labels, xvalues, xlabel, title, path,
                              metric='completion', ylabel='Operational time [s]',
                              legend_loc='upper left'):
    """
    Single-panel ablation summary against the swept parameter: the MEAN
    of *metric* (with its 95% CI, from replication means) together with
    the p50 / p90 / p95 percentiles, all as separate curves on ONE set of
    axes.  (Earlier versions used a 2x2 grid with completion time and a
    raw standard-deviation panel; both are dropped here so every curve
    that remains is about the SAME quantity and can be read at a glance.)

    legend_loc : since operational time typically RISES as the swept
                 parameter increases, the curves are low on the left and
                 high on the right -- the empty corner is therefore
                 upper-LEFT by default, not upper-right.  Pass a different
                 value if a specific study's curve shape needs it (verified
                 per-study by rendering, not assumed).
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    xv = np.asarray(xvalues, dtype=float)

    ci = [mean_ci(results[lb]['rep_means'][metric]) for lb in labels]
    mean = np.array([c['mean'] for c in ci])
    lo = np.array([c['lo'] for c in ci])
    hi = np.array([c['hi'] for c in ci])

    def percentile_series(q):
        return np.array([np.percentile([r[metric] for r in results[lb]['per_ac']], q)
                         for lb in labels])

    ax.plot(xv, mean, 'o-', lw=2.4, color='#1a4fa0', label='mean', zorder=5)
    ax.fill_between(xv, lo, hi, alpha=0.22, color='#1a4fa0',
                    label='95% CI of the mean', zorder=1)
    ax.plot(xv, percentile_series(50), 's--', lw=1.8, color='#2e8b57',
           label='p50 (median)')
    ax.plot(xv, percentile_series(90), '^--', lw=1.8, color='#d97706',
           label='p90')
    ax.plot(xv, percentile_series(95), 'D--', lw=1.8, color='#b91c1c',
           label='p95')

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(f"Mean and percentiles of {ylabel.lower().rstrip(' [s]')} "
                f"vs {xlabel}", fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend(loc=legend_loc, fontsize=9.5, framealpha=0.95)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def plot_boxplots(results, labels, title, path, metric='completion',
                  ylabel='Operational time [s]', param_definition=None,
                  legend_loc=None):
    """
    Single-panel box plot of *metric* across configurations (one box per
    configuration).  param_definition, if given, is shown as a subtitle
    under the main title (e.g. defining the swept parameter's formula).
    """
    fig, ax = plt.subplots(figsize=(9, 6.5))
    data = [[r[metric] for r in results[lb]['per_ac']] for lb in labels]
    bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True,
                    medianprops=dict(color='black', lw=1.6))
    cmap = plt.get_cmap('viridis')
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(cmap(i / max(1, len(labels) - 1)))
        patch.set_alpha(0.75)
    ax.set_ylabel(ylabel, fontweight='bold')
    full_title = ylabel.rstrip(' [s]') + (
        f"\n({param_definition})" if param_definition else "")
    ax.set_title(full_title, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=20)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


# ============================================================================
# SECTION 7b — COMPUTATION-TIME FIGURES / REPORT
# ============================================================================
# The wall-clock time to schedule + constraint-verify ONE replication is
# recorded for every replication of every configuration by run_study (stored
# under results[label]['comp_times'], in seconds).  These helpers turn that
# record into the same two views used for the operational-time metric -- a
# per-configuration box plot and a mean-vs-parameter curve -- reported here
# in milliseconds.
# ============================================================================

def _comp_times_ms(results, lb):
    """Per-replication computation time [ms] for one configuration."""
    ct = np.asarray(results[lb].get('comp_times', []), dtype=float)
    return ct * 1000.0


def plot_computation_time_boxplot(results, labels, title, path,
                                  param_definition=None):
    """
    Box plot of the per-replication computation time (one box per
    configuration), in milliseconds.  Shows how the solver's run time --
    not just the aircraft's delay -- responds to the swept parameter.
    """
    fig, ax = plt.subplots(figsize=(9, 6.5))
    data = [_comp_times_ms(results, lb) for lb in labels]
    bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True,
                    medianprops=dict(color='black', lw=1.6))
    cmap = plt.get_cmap('plasma')
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(cmap(i / max(1, len(labels) - 1)))
        patch.set_alpha(0.75)
    ax.set_ylabel("computation time per replication [ms]", fontweight='bold')
    full_title = "Computation time per replication" + (
        f"\n({param_definition})" if param_definition else "")
    ax.set_title(full_title, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=20)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def plot_computation_time_average(results, labels, xvalues, xlabel, title, path,
                                  param_definition=None):
    """
    Mean per-replication computation time [ms] against the swept parameter,
    with a 95% confidence interval built from the i.i.d. replication timings
    (same estimator as mean_ci used for the delay metrics).
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    xv = np.asarray(xvalues, dtype=float)

    mean, lo, hi = [], [], []
    for lb in labels:
        ci = mean_ci(_comp_times_ms(results, lb))
        mean.append(ci['mean'])
        lo.append(ci['lo'])
        hi.append(ci['hi'])
    mean = np.array(mean); lo = np.array(lo); hi = np.array(hi)

    ax.plot(xv, mean, 'o-', lw=2.4, color='#7a1fa0', label='mean', zorder=5)
    ax.fill_between(xv, lo, hi, alpha=0.22, color='#7a1fa0',
                    label='95% CI of the mean', zorder=1)

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel("computation time per replication [ms]", fontweight='bold')
    sub = f"\n({param_definition})" if param_definition else ""
    ax.set_title("Mean computation time vs " + xlabel + sub, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=9.5, framealpha=0.95)

    fig.suptitle(study_title(title), fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)


def write_computation_time(results, labels, outdir, prefix,
                           param_name, param_values):
    """
    Write the per-configuration computation-time summary to
    <prefix>_computation_time.csv (mean / std / percentiles, in ms) and echo
    it to stdout, so the timing is recorded numerically alongside the two
    figures rather than only shown graphically.
    """
    os.makedirs(outdir, exist_ok=True)
    cpath = os.path.join(outdir, f"{prefix}_computation_time.csv")
    cols = [param_name, 'n_rep', 'comp_ms_mean', 'comp_ms_std',
            'comp_ms_p50', 'comp_ms_p90', 'comp_ms_p95',
            'comp_ms_mean_CI_lo', 'comp_ms_mean_CI_hi']
    lines = ["COMPUTATION TIME PER REPLICATION [ms]"]
    lines.append(f"{param_name:>12} | {'n_rep':>6} {'mean':>9} {'std':>8} "
                 f"{'p50':>8} {'p90':>8} {'p95':>8}")
    with open(cpath, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for lb, pv in zip(labels, param_values):
            ct = _comp_times_ms(results, lb)
            ci = mean_ci(ct)
            if ct.size:
                row = {param_name: pv, 'n_rep': ct.size,
                       'comp_ms_mean': f"{ct.mean():.4f}",
                       'comp_ms_std': f"{ct.std(ddof=1) if ct.size > 1 else 0.0:.4f}",
                       'comp_ms_p50': f"{np.percentile(ct, 50):.4f}",
                       'comp_ms_p90': f"{np.percentile(ct, 90):.4f}",
                       'comp_ms_p95': f"{np.percentile(ct, 95):.4f}",
                       'comp_ms_mean_CI_lo': f"{ci['lo']:.4f}",
                       'comp_ms_mean_CI_hi': f"{ci['hi']:.4f}"}
                w.writerow(row)
                lines.append(f"{pv:>12} | {ct.size:>6} {ct.mean():9.3f} "
                             f"{(ct.std(ddof=1) if ct.size > 1 else 0.0):8.3f} "
                             f"{np.percentile(ct, 50):8.3f} "
                             f"{np.percentile(ct, 90):8.3f} "
                             f"{np.percentile(ct, 95):8.3f}")
    print("Saved:", cpath)
    print("\n".join(lines))


# ============================================================================
# SECTION 8 — REPORT WRITERS
# ============================================================================

def write_reports(results, labels, outdir, prefix, param_name, param_values,
                  header_lines):
    """
    Write the three machine- and human-readable artefacts of a study:
      <prefix>_summary.csv      one row per configuration (the paper table)
      <prefix>_per_aircraft.csv every aircraft of every replication (raw)
      <prefix>_report.txt       formatted report incl. paired CRN comparison
    """
    os.makedirs(outdir, exist_ok=True)

    # ---- summary table -------------------------------------------------
    spath = os.path.join(outdir, f"{prefix}_summary.csv")
    cols = [param_name, 'n_aircraft', 'n_rep',
            'avg_delay_s',                      # == mean operational time
            'operational_mean', 'operational_var', 'operational_std',
            'operational_p50', 'operational_p90', 'operational_p95',
            'operational_mean_CI_lo', 'operational_mean_CI_hi',
            'ideal_mean', 'ideal_var',
            'waiting_mean', 'waiting_var', 'waiting_std',
            'waiting_p50', 'waiting_p90', 'waiting_p95',
            'waiting_mean_CI_lo', 'waiting_mean_CI_hi',
            'mean_aircraft_per_replication']
    with open(spath, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for lb, pv in zip(labels, param_values):
            R = results[lb]
            C = describe([r['completion'] for r in R['per_ac']])
            I = describe([r['ideal'] for r in R['per_ac']])
            W = describe([r['waiting'] for r in R['per_ac']])
            ciC = mean_ci(R['rep_means']['completion'])
            ciW = mean_ci(R['rep_means']['waiting'])
            w.writerow({
                param_name: pv, 'n_aircraft': C['n'], 'n_rep': ciC['n_rep'],
                'avg_delay_s': f"{C['mean']:.4f}",   # delay = t0 - ETA = C
                'operational_mean': f"{C['mean']:.4f}", 'operational_var': f"{C['var']:.4f}",
                'operational_std': f"{C['std']:.4f}", 'operational_p50': f"{C['p50']:.4f}",
                'operational_p90': f"{C['p90']:.4f}", 'operational_p95': f"{C['p95']:.4f}",
                'operational_mean_CI_lo': f"{ciC['lo']:.4f}",
                'operational_mean_CI_hi': f"{ciC['hi']:.4f}",
                'ideal_mean': f"{I['mean']:.4f}", 'ideal_var': f"{I['var']:.4f}",
                'waiting_mean': f"{W['mean']:.4f}", 'waiting_var': f"{W['var']:.4f}",
                'waiting_std': f"{W['std']:.4f}", 'waiting_p50': f"{W['p50']:.4f}",
                'waiting_p90': f"{W['p90']:.4f}", 'waiting_p95': f"{W['p95']:.4f}",
                'waiting_mean_CI_lo': f"{ciW['lo']:.4f}",
                'waiting_mean_CI_hi': f"{ciW['hi']:.4f}",
                'mean_aircraft_per_replication':
                    f"{R['n_aircraft_per_rep'].mean():.2f}",
            })
    print("Saved:", spath)

    # ---- raw per-aircraft ----------------------------------------------
    rpath = os.path.join(outdir, f"{prefix}_per_aircraft.csv")
    with open(rpath, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([param_name, 'uav_id', 'eta', 'entry_sector', 's2', 's1',
                    'operational', 'ideal', 'waiting', 'w_entry_defer',
                    'w_hold_outer', 'w_hold_inner', 'w_route_penalty'])
        for lb, pv in zip(labels, param_values):
            for r in results[lb]['per_ac']:
                w.writerow([pv, r['id'], f"{r['eta']:.3f}", r['entry_sector'],
                            r['s2'], r['s1'], f"{r['completion']:.4f}",
                            f"{r['ideal']:.4f}", f"{r['waiting']:.4f}",
                            f"{r['w_entry_defer']:.4f}", f"{r['w_hold_outer']:.4f}",
                            f"{r['w_hold_inner']:.4f}", f"{r['w_route_penalty']:.4f}"])
    print("Saved:", rpath)

    # ---- human-readable report -----------------------------------------
    L = list(header_lines)
    L.append("")
    L.append("=" * 100)
    L.append("AVERAGE DELAY PER CONFIGURATION")
    L.append("=" * 100)
    L.append("NOTE ON TERMINOLOGY: in uam_base the per-aircraft delay is")
    L.append("    delay_i = t0_i - ETA_i")
    L.append("which is EXACTLY the operational time (t0 - ETA) used throughout")
    L.append("this report - the two names denote the same quantity.  With all")
    L.append("priorities equal (alpha = 1) the average delay also equals the")
    L.append("paper's objective J = (1/N) sum alpha_i (t0_i - ETA_i).")
    L.append("-" * 100)
    L.append(f"{param_name:>12} | {'avg delay [s]':>14} {'95% CI of mean':>26} | "
             f"{'ideal [s]':>10} {'avg waiting [s]':>16}")
    L.append("-" * 100)
    for lb, pv in zip(labels, param_values):
        R = results[lb]
        C = describe([r['completion'] for r in R['per_ac']])
        I = describe([r['ideal'] for r in R['per_ac']])
        W = describe([r['waiting'] for r in R['per_ac']])
        ci = mean_ci(R['rep_means']['completion'])
        L.append(f"{pv:>12} | {C['mean']:14.2f} "
                 f"{'[' + format(ci['lo'], '8.2f') + ', ' + format(ci['hi'], '8.2f') + ']':>26} | "
                 f"{I['mean']:10.2f} {W['mean']:16.2f}")
    L.append("")
    L.append("=" * 100)
    L.append("RESULTS: operational time  C = t0 - ETA   |   ideal I (unimpeded)"
             "   |   waiting W = C - I")
    L.append("=" * 100)
    L.append(f"{param_name:>12} | {'mean C':>9} {'var C':>10} {'sd C':>8} | "
             f"{'mean I':>8} | {'mean W':>9} {'var W':>10} {'sd W':>8} | "
             f"{'p90 W':>8} {'p95 W':>8}")
    L.append("-" * 100)
    for lb, pv in zip(labels, param_values):
        R = results[lb]
        C = describe([r['completion'] for r in R['per_ac']])
        I = describe([r['ideal'] for r in R['per_ac']])
        W = describe([r['waiting'] for r in R['per_ac']])
        L.append(f"{pv:>12} | {C['mean']:9.2f} {C['var']:10.1f} {C['std']:8.2f} | "
                 f"{I['mean']:8.2f} | {W['mean']:9.2f} {W['var']:10.1f} "
                 f"{W['std']:8.2f} | {W['p90']:8.2f} {W['p95']:8.2f}")

    L.append("")
    L.append("95% CONFIDENCE INTERVALS FOR THE MEAN "
             "(from independent replication means)")
    L.append("-" * 100)
    for lb, pv in zip(labels, param_values):
        ciC = mean_ci(results[lb]['rep_means']['completion'])
        ciW = mean_ci(results[lb]['rep_means']['waiting'])
        L.append(f"{pv:>12} | operational {ciC['mean']:8.2f} "
                 f"[{ciC['lo']:8.2f}, {ciC['hi']:8.2f}]   "
                 f"waiting {ciW['mean']:8.2f} [{ciW['lo']:8.2f}, {ciW['hi']:8.2f}]"
                 f"   (n_rep={ciC['n_rep']})")

    L.append("")
    L.append("PAIRED COMPARISON vs REFERENCE CONFIGURATION "
             f"'{labels[0]}'  (common random numbers)")
    L.append("Because replications are matched, these paired intervals are")
    L.append("much tighter than differencing the unpaired means above.")
    L.append("-" * 100)
    # internal metric key -> the name shown to the reader
    _display = {'completion': 'operational', 'waiting': 'waiting'}
    for metric in ('completion', 'waiting'):
        L.append(f"  [{_display[metric]}]")
        for row in paired_difference(results, labels, metric):
            sig = "significant" if (row['lo'] > 0 or row['hi'] < 0) else "not significant"
            L.append(f"    {row['label']:>22}: delta = {row['delta_mean']:+8.2f}s "
                     f"[{row['lo']:+8.2f}, {row['hi']:+8.2f}]  ({sig})")

    L.append("")
    L.append("WAITING-TIME DECOMPOSITION (mean seconds per aircraft)")
    L.append("W = deferred outer-ring entry + extra outer hold + extra inner "
             "hold + route penalty")
    L.append("-" * 100)
    L.append(f"{param_name:>12} | {'entry defer':>12} {'outer hold':>12} "
             f"{'inner hold':>12} {'route pen.':>12} | {'total W':>10}")
    for lb, pv in zip(labels, param_values):
        P = results[lb]['per_ac']
        a = np.mean([r['w_entry_defer'] for r in P])
        b = np.mean([r['w_hold_outer'] for r in P])
        c_ = np.mean([r['w_hold_inner'] for r in P])
        d = np.mean([r['w_route_penalty'] for r in P])
        L.append(f"{pv:>12} | {a:12.2f} {b:12.2f} {c_:12.2f} {d:12.2f} | "
                 f"{a+b+c_+d:10.2f}")
    L.append("=" * 100)

    tpath = os.path.join(outdir, f"{prefix}_report.txt")
    with open(tpath, 'w', encoding='utf-8') as f:
        f.write("\n".join(L) + "\n")
    print("Saved:", tpath)
    print("\n".join(L))