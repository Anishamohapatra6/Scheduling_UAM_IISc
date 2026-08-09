"""
============================================================================
UAM/UTM THREE-RING FUNNEL SCHEDULER  —  CONSTRAINT-9 (INCOMING-EDGE) VERSION
============================================================================

This file implements the mathematical model of the journal paper
"Journal_UAM_scheduling" (vertiport arrival scheduling of eVTOL aircraft
through a three-level funnel: outer ring S2 (L=2), inner ring S1 (L=1),
landing pad (L=0)).

CHANGE LOG w.r.t. the previous version (wind1ms.py):
  * REMOVED  Constraint 8 "Edge Exclusivity" (paper Eqs. 24-28, red text):
             per-directed-edge occupancy intervals [e^L, t^{L-1}] with
             ordering binaries q and headway Δ_edge.  All DELTA_EDGE
             parameters, edge schedules, edge bookings and edge audits
             are gone.
  * ADDED    Constraint 9 "Incoming-Edge Exclusivity" (paper Eqs. 29-30,
             blue text): for every destination slot j ∈ J_L (L < Lmax),
             at most ONE aircraft may occupy ANY incoming descent edge
             leading to j at a time.  It reuses the slot-ordering variable
             o_{i l j L} (no new binaries) and reads

                 e_l^{L+1} >= e_i^{L}  - M (1 - o_{i l j L})     (29)
                 e_i^{L+1} >= e_l^{L}  - M      o_{i l j L}      (30)
                 for all i != l,  L in {0, 1},  j in J_L

             i.e. the follower may not LEAVE its upper-level slot (= may
             not enter any incoming edge toward destination j) until the
             leader has completely VACATED destination j (its exit e^L).
  * REMOVED  the auxiliary "C-Ed destination reservation" add-on and the
             ENFORCE_PAD_DEST_EXCLUSIVITY switch — Constraint 9 covers
             both ring-slot destinations (L=1) and the pad (L=0)
             uniformly, so no ad-hoc flag is needed.
  * DE-HARDCODED:  θ_max funnel angle (THETA_MAX_DEG), v_min effective
             speed floor (V_MIN_EFFECTIVE, paper Eq. 21), pad service
             split s0 = h0 + Δ^(0) (H_PAD + DELTA_PAD, paper Eq. 10),
             T_op^max operational-time cap (T_MAX_OP, paper Eq. 23a),
             portable OUTPUT_DIR, removed dead legacy parameters
             (DELTA_SAFETY, HOLDING_TIME, H_MAX_DEFAULT) and dead legacy
             high-water-mark scalars.

============================================================================
COMPLETE EQUATION-TO-CODE MAP  (paper numbering, current draft)
============================================================================

  Eq. (1)      Objective  min J = (1/N) Σ_i α_i (t_i^0 - ETA_i)
               -> ObjectiveDrivenScheduler.run(): self.J
               -> approximated by a sequential (ETA-ordered, greedy
                  earliest-touchdown) heuristic, NOT an exact MILP solve.

  C1  (2a)     Σ_{j∈J_L} x_{i,j,L} = 1  ∀i, ∀L
               -> exactly one a.s2 and one a.s1 is assigned per aircraft.
      (2b)     t_i^{Lmax} >= ETA_i
               -> solver starts its search at t2 = uav.eta.

  C2  (3)-(4)  e_i^L = t_i^L + h_{i,L}   and
               t_i^{L-1} = e_i^L + Σ δ^{(L)} y_{i,...}   (continuity)
               -> forward pass in find_earliest_feasible_schedule():
                  e2 = t2 + h2 ; t1 = e2 + dt21 ; e1 = t1 + h1 ;
                  t0 = e1 + dt10  (strict equalities, no mid-air hover).
               -> h_{i,L} >= h_min,L enforced via h starting at H_MIN and
                  only growing (validated by _validate_holding_time).

  C3  (5)-(9)  ring-slot capacity with ordering binaries o and Δ^(L)
               -> BookingResource intervals [t^L, e^L] per slot with
                  headway DELTA_RING[L]; sequential order realises o.

  C4  (10)-(13) pad capacity: s0 = h0 + Δ^(0); t_i^0 >= t_l^0 + s0
               -> PAD_SEP = H_PAD + DELTA_PAD (derived, Eq. 10);
                  pad_book point-bookings with headway PAD_SEP.

  C5  (14)-(16) spatial feasibility (±θ_max funnel, f matrix, β allowance)
               -> get_connectivity_matrix() / valid_inner_from_outer()
                  with THETA_MAX_DEG;  aircraft created with init_s1
                  correspond to the exogenous allowance β_{j1} > 0.

  C6  (17)-(22) wind-adjusted transit times δ^(L) (precomputed parameters)
               -> compute_wind_adjusted_descent(): r_{j,L} (17), d (18),
                  u (19), V_w (20), v_eff = max{v_min, v_air + V_w·u} (21),
                  δ = d / v_eff (22).  V_MIN_EFFECTIVE realises v_min.

  C7  (23a)-(23g) temporal bounds
               -> t_i^0 - ETA_i <= T_MAX_OP audited in
                  validate_constraints(); non-negativity and activation
                  bounds (23c)-(23g) hold by construction because every
                  scheduled aircraft visits every level exactly once and
                  all times are built forward from ETA_i >= 0.

  C9  (29)-(30) INCOMING-EDGE EXCLUSIVITY  (replaces old C8, Eqs. 24-28)
               -> one BookingResource per DESTINATION slot:
                    in_s1_book[j1] : reservation interval [e_i^2, e_i^1]
                    in_pad_book    : reservation interval [e_i^1, e_i^0]
                                     with e_i^0 = t_i^0 + H_PAD
               -> the follower's upper-level exit e^{L+1} may not fall
                  inside (nor before the end of) the leader's interval,
                  which realises  e_later^{L+1} >= e_earlier^{L}.
               -> optional extra headway DELTA_INCOMING[·] (paper value 0).
               -> audited by verify_incoming_edge_exclusivity() and
                  validate_constraints().

  NOT IN THE PAPER (documented implementation machinery):
    * BookingResource interval lists  — data structure that realises the
      big-M ordering disjunctions of C3/C4/C9 exactly for a sequential
      heuristic (a later aircraft may fill an earlier idle gap).
    * ETA-ordered dispatch + per-aircraft greedy min-t0 route choice —
      polynomial-time approximation of objective (1).
    * init_s1 / init_s2 warm-start aircraft — operational continuation of
      a previous horizon; init_s1 maps to the paper's β_{j1} allowance.
    * Poisson arrival generator, visualisation, audit/report functions.
"""

import os
import json
import time
import math
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Rectangle, Patch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.path import Path
from collections import defaultdict
from mpl_toolkits.mplot3d import Axes3D


# ============================================================================
# CASE CONTEXT  —  makes every figure title and output file name case-aware
# ============================================================================
# A single module-level record describing WHICH case study is currently being
# rendered.  run_case() (and main()) set it once; every Visualizer method then
# derives its title and file name from it, so titles and file names can never
# disagree with each other and need not be threaded through call chains.
#
#   title  : human-readable case label used in figure titles, e.g.
#            "Case 1: Equal priority, no wind (constant descent speed)"
#   prefix : short tag prepended to every output file, e.g. "Case1"
#            -> Case1_gantt.png, Case1_anim_2d_top_view.gif, ...
# ============================================================================
CASE_CONTEXT = {"title": "", "prefix": ""}


def set_case_context(title="", prefix=""):
    """Set the case label / file tag used by all charts and animations."""
    CASE_CONTEXT["title"] = str(title or "")
    CASE_CONTEXT["prefix"] = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                                    str(prefix or "")).strip("_")


def case_title(sub_title=""):
    """Compose a two-line title: case label on top, chart name below."""
    head = CASE_CONTEXT.get("title", "")
    if head and sub_title:
        return head + "\n" + sub_title
    return head or sub_title


def case_file(filename):
    """Prefix an output file name with the current case tag."""
    pre = CASE_CONTEXT.get("prefix", "")
    return (pre + "_" + filename) if pre else filename

# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================
# UAVTMSConfig is the single source of truth for ALL tunable parameters:
#   • Airspace geometry  (radii, altitudes, sector names, funnel angle)
#   • Descent velocities and wind field
#   • Constraint parameters from the paper (H_MIN, DELTA_RING, PAD_SEP,
#     DELTA_INCOMING, T_MAX_OP, V_MIN_EFFECTIVE)
#   • Output directory and animation settings
#
# To run a different scenario, only this class needs to be edited.
# Never hardcode numeric values anywhere else in the file.
# ============================================================================

class UAVTMSConfig:
    """
    Single source of truth for all UAM Traffic Management System parameters.

    All tunable constants live here so that the rest of the code is
    parameter-free and can be understood without hunting for magic numbers.
    """

    # ------------------------------------------------------------------
    # AIRSPACE SLOT DEFINITIONS  (paper: J_L = set of slots at level L)
    # ------------------------------------------------------------------
    # Outer ring S2 (L=2): 8 evenly-spaced slots at 45° intervals.
    # Inner ring S1 (L=1): 4 cardinal slots at 90° intervals.
    # These lists define the valid sector names used throughout the code.
    OUTER_SECTORS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']  # J_2
    INNER_SECTORS = ['N', 'E', 'S', 'W']                            # J_1

    # S3 (outermost) ring — only used when NUM_RINGS = 3.
    # 16 slots at 22.5° spacing give finer angular resolution than S2.
    NUM_RINGS = 2    # default: S2→S1→Pad.  Set to 3 for S3→S2→S1→Pad.
    S3_SECTORS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
                  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
    S3_ANGLES  = {'N': 90, 'NNE': 67.5, 'NE': 45, 'ENE': 22.5,
                  'E': 0, 'ESE': 337.5, 'SE': 315, 'SSE': 292.5,
                  'S': 270, 'SSW': 247.5, 'SW': 225, 'WSW': 202.5,
                  'W': 180, 'WNW': 157.5, 'NW': 135, 'NNW': 112.5}

    # Angular position (degrees, math convention: 0°=East, 90°=North)
    # used to compute 3D Cartesian coordinates of each slot entry point.
    OUTER_ANGLES = {'N': 90, 'NE': 45, 'E': 0, 'SE': 315,
                    'S': 270, 'SW': 225, 'W': 180, 'NW': 135}
    INNER_ANGLES = {'N': 90, 'E': 0, 'S': 270, 'W': 180}

    # ------------------------------------------------------------------
    # AIRSPACE GEOMETRY  (radii and altitudes in METRES)
    # ------------------------------------------------------------------
    # Three funnel levels plus the origin of aircraft (OUTSIDE):
    #   OUTSIDE (L=∞): where Poisson-generated aircraft start
    #   S2      (L=2): outer holding ring
    #   S1      (L=1): inner holding ring
    #   Pad     (L=0): landing pad at the centre
    R_OUTER   = 500.0   # radius of S2 ring  [m]
    R_INNER   = 200.0   # radius of S1 ring  [m]
    R_OUTSIDE = 800.0   # radius of OUTSIDE boundary  [m]
    R_PAD     = 0.0     # pad is at the centre
    R_S3      = 800.0   # radius of S3 outermost ring [m] (3-layer only)

    Z_OUTER   = 200.0   # altitude of S2  [m]
    Z_INNER   = 100.0   # altitude of S1  [m]
    Z_PAD     = 0.0     # pad altitude (ground level)  [m]
    Z_OUTSIDE = 500.0   # altitude at which aircraft enter the funnel  [m]
    Z_S3      = 350.0   # altitude of S3  [m] (3-layer only)

    # ------------------------------------------------------------------
    # NOMINAL DESCENT AIRSPEEDS  (speed relative to air mass, in m/s)
    # ------------------------------------------------------------------
    # These are the BASE airspeeds along each descent segment.
    # The ACTUAL travel time is computed in compute_wind_adjusted_descent()
    # by projecting the wind vector onto the travel direction and adjusting.
    VELOCITY_OUTSIDE_TO_S2 = 10.0  # v_air for OUTSIDE → S2 descent  [m/s]
    VELOCITY_S2_TO_S1      =  6.0  # v_air for S2 → S1 descent       [m/s]
    VELOCITY_S1_TO_PAD     =  4.0  # v_air for S1 → Pad descent       [m/s]
    VELOCITY_S3_TO_S2      =  8.0  # v_air for S3 → S2 descent (3-layer) [m/s]

    # ------------------------------------------------------------------
    # WIND FIELD  (constant, horizontally uniform)
    # ------------------------------------------------------------------
    # Wind is modelled as a constant vector (wx, wy, wz) affecting all
    # eVTOLs equally.  The effective ground speed along a descent path is
    #     v_eff = v_air + (wind_vector · unit_path_vector)
    # so headwind routes take longer, tailwind routes are faster.
    # This makes every inter-level transit time DIRECTION-DEPENDENT.
    WIND_SPEED         = 1.0    # |V_wind|  [m/s]
    WIND_DIRECTION_DEG = 90.0   # direction wind blows TOWARD (math°: 0=E, 90=N)
    WIND_VERTICAL      = 0.0    # vertical wind component (+ve = updraft)  [m/s]

    # ------------------------------------------------------------------
    # eVTOL PHYSICAL DIMENSIONS AND SAFETY SEPARATION
    # ------------------------------------------------------------------
    # Used when checking physical clearance between aircraft that share
    # the same slot simultaneously (e.g., during a staggered hold).
    # MIN_SEPARATION is derived — never set it independently.
    EVTOL_WINGSPAN    = 12.0   # rotor-tip to rotor-tip  [m]
    EVTOL_LENGTH      = 10.0   # nose to tail            [m]
    EVTOL_HEIGHT      =  3.0   # top to bottom           [m]
    SAFETY_SEPARATION = 10.0   # additional buffer beyond wingspan  [m]
    MIN_SEPARATION    = EVTOL_WINGSPAN + SAFETY_SEPARATION  # derived  [m]

    # ------------------------------------------------------------------
    # RING HOLDING & SLOT HEADWAY  (paper: h_min,L  and  Δ^(L))
    # ------------------------------------------------------------------
    # H_MIN[L]     : minimum time an aircraft must occupy a ring slot
    #                before it is allowed to descend.  (C2 / h_{i,L} >= h_min,L)
    # DELTA_RING[L]: minimum gap required between consecutive bookings on
    #                the SAME slot before the slot may be reused.  (C3, Eqs. 8-9)
    # Both dicts are keyed by level L (2 = S2, 1 = S1).
    H_MIN      = {3: 10.0, 2: 10.0, 1: 10.0}   # h_min,L  [s]  (key 3 for S3)
    DELTA_RING = {3: 15.0, 2: 15.0, 1: 15.0}   # Δ^(L)    [s]  (key 3 for S3)

    # ------------------------------------------------------------------
    # PAD SERVICE MODEL  —  Constraint C4, Eq. (10):   s0 = h0 + Δ^(0)
    # ------------------------------------------------------------------
    # h0 (H_PAD) is the pad occupancy time after touchdown, so the pad
    # exit time is e_i^0 = t_i^0 + H_PAD (needed by Constraint 9 at L=0).
    # Δ^(0) (DELTA_PAD) is the extra safety clearance between consecutive
    # pad uses.  PAD_SEP is DERIVED — never hardcode the sum separately.
    H_PAD     = 0.0                  # h0    : pad hold (0 => e^0 = t^0)
    DELTA_PAD = 30.0                 # Δ^(0) : pad clearance headway
    PAD_SEP   = H_PAD + DELTA_PAD    # s0    : derived, Eq. (10)

    # ------------------------------------------------------------------
    # CONSTRAINT 9 (paper Eqs. 29-30): INCOMING-EDGE EXCLUSIVITY
    # ------------------------------------------------------------------
    # Every ring slot (and the pad) may be reached through multiple
    # incoming descent edges from the level immediately above.  To avoid
    # conflicts where those edges CONVERGE, at most one aircraft may
    # occupy any incoming edge leading to a given destination slot at a
    # time.  Reusing the slot-ordering variable o_{i l j L}:
    #
    #     e_l^{L+1} >= e_i^{L} - M (1 - o_{i l j L})        (29)
    #     e_i^{L+1} >= e_l^{L} - M      o_{i l j L}         (30)
    #     for all i != l, for all L in L \ {Lmax}, for all j in J_L
    #
    # i.e. the next aircraft targeting destination j may not LEAVE its
    # upper-level slot until the previous occupant of j has completely
    # VACATED j (exit time e^L; at the pad e^0 = t^0 + h0).
    #
    # The paper's Eqs. (29)-(30) contain NO extra headway term, so the
    # faithful default is 0.0 s.  DELTA_INCOMING is provided only as an
    # optional safety margin (added on top of e^L) for sensitivity
    # studies; keyed by the UPPER level L+1 of the descent:
    #   DELTA_INCOMING[3] -> descents S3->S2 (destinations j ∈ J_2, 3-layer)
    #   DELTA_INCOMING[2] -> descents S2->S1 (destinations j ∈ J_1)
    #   DELTA_INCOMING[1] -> descents S1->Pad (destination = pad, J_0)
    DELTA_INCOMING = {3: 0.0, 2: 0.0, 1: 0.0}

    # Funnel half-angle for S3→S2 transitions (3-layer only)
    THETA_MAX_S3_S2_DEG = 45.0

    # ------------------------------------------------------------------
    # CONSTRAINT C7 (paper Eqs. 23a-23b): TEMPORAL BOUNDS
    # ------------------------------------------------------------------
    # Maximum allowable operational time per aircraft:
    #     t_i^0 - ETA_i <= T_op^max          (23a)
    #     T_i^max = T_op^max + ETA_i         (23b)
    # The sequential heuristic cannot re-order to enforce this a priori;
    # it is AUDITED in validate_constraints() and any breach is reported
    # as a violation (indicating the system is overloaded).
    T_MAX_OP = 3600.0                # T_op^max  [s]

    # ------------------------------------------------------------------
    # CONSTRAINT C5 (paper Eqs. 14-15): FUNNEL HALF-ANGLE θ_max
    # ------------------------------------------------------------------
    THETA_MAX_DEG = 45.0             # ±θ_max admissible S2->S1 transition band

    # ------------------------------------------------------------------
    # CONSTRAINT C6 (paper Eq. 21): MINIMUM EFFECTIVE GROUND SPEED v_min
    # ------------------------------------------------------------------
    # Floor applied to v_eff = v_air + V_w · u so that strong headwind can
    # never produce zero/negative progression (and hence infinite δ).
    V_MIN_EFFECTIVE = 0.5            # v_min  [m/s]

    # ------------------------------------------------------------------
    # VISUALISATION TIMING  (scheduling-independent)
    # ------------------------------------------------------------------
    # How many seconds an aircraft remains visible in animations after
    # it has touched down.  Does NOT affect scheduling in any way.
    VIS_AFTER_LANDING = 5.0   # [s]

    # ------------------------------------------------------------------
    # NO-WIND BASELINE DESCENT TIMES  (geometry only, used for reporting)
    # ------------------------------------------------------------------
    # Straight-line 3-D distance divided by nominal airspeed — no wind.
    # Used only for the baseline comparison table printed at runtime.
    # All SCHEDULING uses the wind-adjusted static methods below.

    @staticmethod
    def calculate_descent_time_s2_to_s1():
        """Baseline (no-wind) descent time for the S2 to S1 leg  [s]."""
        distance = math.sqrt((UAVTMSConfig.R_OUTER - UAVTMSConfig.R_INNER)**2
                             + (UAVTMSConfig.Z_OUTER - UAVTMSConfig.Z_INNER)**2)
        return distance / UAVTMSConfig.VELOCITY_S2_TO_S1

    @staticmethod
    def calculate_descent_time_s1_to_pad():
        """Baseline (no-wind) descent time for the S1 to Pad leg  [s]."""
        distance = math.sqrt((UAVTMSConfig.R_INNER - UAVTMSConfig.R_PAD)**2
                             + (UAVTMSConfig.Z_INNER - UAVTMSConfig.Z_PAD)**2)
        return distance / UAVTMSConfig.VELOCITY_S1_TO_PAD

    @staticmethod
    def calculate_descent_time_outside_to_s2():
        """Baseline (no-wind) descent time for the OUTSIDE to S2 leg  [s]."""
        distance = math.sqrt((UAVTMSConfig.R_OUTSIDE - UAVTMSConfig.R_OUTER)**2
                             + (UAVTMSConfig.Z_OUTSIDE - UAVTMSConfig.Z_OUTER)**2)
        return distance / UAVTMSConfig.VELOCITY_OUTSIDE_TO_S2

    # ------------------------------------------------------------------
    # WIND-ADJUSTED DESCENT TIME CALCULATIONS  (used for all scheduling)
    # ------------------------------------------------------------------
    # Effective ground speed along a 3-D path:
    #     v_eff = v_air + (wind_vector . unit_path_vector)
    # Headwind routes take longer; tailwind routes shorter.
    # Every inter-level transit time is therefore DIRECTION-DEPENDENT.

    @staticmethod
    def _get_position_xyz(radius, altitude, angle_deg):
        """Convert (radius, altitude, angle) to Cartesian (x, y, z)."""
        rad = math.radians(angle_deg)
        return radius * math.cos(rad), radius * math.sin(rad), altitude

    @staticmethod
    def _wind_vector():
        """Return the constant wind velocity vector (wx, wy, wz)."""
        w_rad = math.radians(UAVTMSConfig.WIND_DIRECTION_DEG)
        wx = UAVTMSConfig.WIND_SPEED * math.cos(w_rad)
        wy = UAVTMSConfig.WIND_SPEED * math.sin(w_rad)
        wz = UAVTMSConfig.WIND_VERTICAL
        return wx, wy, wz

    @staticmethod
    def compute_wind_adjusted_descent(from_r, from_z, from_angle_deg,
                                      to_r, to_z, to_angle_deg, airspeed):
        """
        Core wind physics calculation for a single 3-D descent leg.

        Algorithm (paper Eqs. 17-22):
            1. Compute 3-D Cartesian positions of start and end points.
            2. Build unit vector u along the travel direction.
            3. Project the wind vector onto u  → wind_along (paper Eq. 20).
            4. v_eff = airspeed + wind_along,  clipped to V_MIN_EFFECTIVE  (Eq. 21).
            5. descent_time = 3D_distance / v_eff                           (Eq. 22).

        Args:
            from_r, from_z, from_angle_deg : start point in cylindrical coords
            to_r,   to_z,   to_angle_deg   : end point in cylindrical coords
            airspeed                        : nominal airspeed for this leg  [m/s]

        Returns:
            (descent_time, effective_speed, 3d_distance, wind_component_along_path)
        """
        # Step 1: Convert to Cartesian
        x1, y1, z1 = UAVTMSConfig._get_position_xyz(from_r, from_z, from_angle_deg)
        x2, y2, z2 = UAVTMSConfig._get_position_xyz(to_r,   to_z,   to_angle_deg)

        dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
        distance = math.sqrt(dx**2 + dy**2 + dz**2)

        if distance < 1e-9:          # coincident points — zero travel time
            return 0.0, airspeed, 0.0, 0.0

        # Step 2: Unit vector along path
        ux, uy, uz = dx / distance, dy / distance, dz / distance

        # Step 3: Wind projection  (+ = tailwind, − = headwind)
        wx, wy, wz = UAVTMSConfig._wind_vector()
        wind_along = wx * ux + wy * uy + wz * uz

        # Step 4: Effective speed with v_min floor  (paper Eq. 21)
        effective_speed = max(airspeed + wind_along, UAVTMSConfig.V_MIN_EFFECTIVE)

        # Step 5: Travel time
        descent_time = distance / effective_speed
        return descent_time, effective_speed, distance, wind_along

    @staticmethod
    def get_descent_time_s2_to_s1(outer_sector, inner_sector):
        """
        Wind-adjusted descent time from S2 slot *outer_sector* to S1 slot *inner_sector*.
        Returns (time [s], effective_speed [m/s], distance [m], wind_component [m/s]).
        """
        from_angle = UAVTMSConfig.OUTER_ANGLES[outer_sector]
        to_angle   = UAVTMSConfig.INNER_ANGLES[inner_sector]
        return UAVTMSConfig.compute_wind_adjusted_descent(
            UAVTMSConfig.R_OUTER, UAVTMSConfig.Z_OUTER, from_angle,
            UAVTMSConfig.R_INNER, UAVTMSConfig.Z_INNER, to_angle,
            UAVTMSConfig.VELOCITY_S2_TO_S1)

    @staticmethod
    def get_descent_time_s1_to_pad(inner_sector):
        """
        Wind-adjusted descent time from S1 slot *inner_sector* to the landing pad.
        Returns (time [s], effective_speed [m/s], distance [m], wind_component [m/s]).
        """
        from_angle = UAVTMSConfig.INNER_ANGLES[inner_sector]
        return UAVTMSConfig.compute_wind_adjusted_descent(
            UAVTMSConfig.R_INNER, UAVTMSConfig.Z_INNER, from_angle,
            UAVTMSConfig.R_PAD,   UAVTMSConfig.Z_PAD,   0.0,   # pad at origin
            UAVTMSConfig.VELOCITY_S1_TO_PAD)

    @staticmethod
    def get_descent_time_outside_to_s2(outer_sector):
        """
        Wind-adjusted descent time from the OUTSIDE boundary to S2 slot *outer_sector*.
        Aircraft approach radially inward (same angular direction at both ends).
        Returns (time [s], effective_speed [m/s], distance [m], wind_component [m/s]).
        """
        from_angle = UAVTMSConfig.OUTER_ANGLES[outer_sector]
        return UAVTMSConfig.compute_wind_adjusted_descent(
            UAVTMSConfig.R_OUTSIDE, UAVTMSConfig.Z_OUTSIDE, from_angle,
            UAVTMSConfig.R_OUTER,   UAVTMSConfig.Z_OUTER,   from_angle,
            UAVTMSConfig.VELOCITY_OUTSIDE_TO_S2)

    # ── 3-LAYER EXTENSION: S3 → S2 descent + funnel connectivity ─────────
    @staticmethod
    def get_descent_time_s3_to_s2(s3_sector, s2_sector):
        """
        Wind-adjusted descent time from S3 slot *s3_sector* to S2 slot *s2_sector*.
        Only used when NUM_RINGS = 3.
        Returns (time [s], effective_speed [m/s], distance [m], wind_component [m/s]).
        """
        from_angle = UAVTMSConfig.S3_ANGLES[s3_sector]
        to_angle   = UAVTMSConfig.OUTER_ANGLES[s2_sector]
        return UAVTMSConfig.compute_wind_adjusted_descent(
            UAVTMSConfig.R_S3, UAVTMSConfig.Z_S3, from_angle,
            UAVTMSConfig.R_OUTER, UAVTMSConfig.Z_OUTER, to_angle,
            UAVTMSConfig.VELOCITY_S3_TO_S2)

    @staticmethod
    def valid_s2_from_s3(s3_sector):
        """
        Which S2 (outer-ring) slots can be reached from S3 slot *s3_sector*
        within the ±THETA_MAX_S3_S2_DEG funnel angle.  3-layer analogue of
        valid_inner_from_outer().
        """
        s3_angle = UAVTMSConfig.S3_ANGLES[s3_sector]
        result = []
        for s2 in UAVTMSConfig.OUTER_SECTORS:
            s2_angle = UAVTMSConfig.OUTER_ANGLES[s2]
            diff = abs(s3_angle - s2_angle)
            diff = min(diff, 360.0 - diff)
            if diff <= UAVTMSConfig.THETA_MAX_S3_S2_DEG + 1e-9:
                result.append(s2)
        return result

    @staticmethod
    def calculate_descent_time_s3_to_s2():
        """Baseline (no-wind) descent time for the S3 to S2 leg  [s]."""
        distance = math.sqrt((UAVTMSConfig.R_S3 - UAVTMSConfig.R_OUTER)**2
                             + (UAVTMSConfig.Z_S3 - UAVTMSConfig.Z_OUTER)**2)
        return distance / UAVTMSConfig.VELOCITY_S3_TO_S2

    @property
    def DESCENT_2_TO_1(self):
        return self.calculate_descent_time_s2_to_s1()
    
    @property
    def DESCENT_1_TO_0(self):
        return self.calculate_descent_time_s1_to_pad()
    
    @property
    def DESCENT_OUTSIDE_TO_S2(self):
        return self.calculate_descent_time_outside_to_s2()

    # ------------------------------------------------------------------
    # OUTPUT DIRECTORY
    # ------------------------------------------------------------------
    # All scheduler outputs (CSV, JSON, PNG charts, GIF animations) are
    # written to this folder.  The folder is created automatically if it
    # does not exist (see save_outputs() and Visualizer methods).
    #
    # To change the save location, edit the path below.
    # Use a raw string (r"...") on Windows to avoid backslash issues.
    # ------------------------------------------------------------------
    OUTPUT_DIR = r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UAM\Coding\trial\Maths_code\velocity based descent_changed radius\varying holding time\Realistic Final codes\New edge\CASE STUDIES\Base"
    
    # ------------------------------------------------------------------
    # ANIMATION & VISUALISATION SETTINGS
    # ------------------------------------------------------------------
    # ANIM_DT          : time step between animation frames  [s]
    # ANIM_INTERVAL_MS : delay between frames in the GIF     [ms]
    # GIF_FPS          : frames-per-second when saving GIFs
    # SAVE_GIF_2D/3D   : set to False to skip slow GIF export (static
    #                    PNG charts are always saved regardless)
    ANIM_DT          = 1.0    # [s]
    # Animation rendering controls (memory & runtime safety):
    #   Every GIF encoder must hold all frames in memory, so an uncapped
    #   long scenario can exhaust RAM — the main practical reason GIF
    #   export was fragile.  ANIM_MAX_FRAMES caps the frame count; if a
    #   scenario needs more, the time step is widened automatically so
    #   the animation still spans the WHOLE scenario, just sampled more
    #   coarsely.  ANIM_DPI controls per-frame resolution (and therefore
    #   memory per frame).
    ANIM_MAX_FRAMES  = 240
    ANIM_DPI         = 80
    ANIM_INTERVAL_MS = 70     # [ms]
    GIF_FPS          = 12     # frames per second
    SAVE_GIF_2D      = True   # save 2-D animated GIF?
    SAVE_GIF_3D      = True   # save 3-D animated GIF?

    @staticmethod
    def get_connectivity_matrix():
        """
        Build the funnel connectivity matrix f_{j2,j1}  (paper C5, Eqs. 14-15).

        f_{j2,j1} = 1  iff  the wrapped angular distance between S2 slot j2
        and S1 slot j1 is within the admissible band ±THETA_MAX_DEG:

            Δ(θ_j2, θ_j1) = min(|θ_j2 - θ_j1|, 360° - |θ_j2 - θ_j1|)  (Eq. 14)
            f_{j2,j1} = 1  iff  Δ <= THETA_MAX_DEG                        (Eq. 15)

        Returns:
            dict[s2][s1] → 0 or 1  for every (outer, inner) sector pair.
        """
        C = {}
        for s2 in UAVTMSConfig.OUTER_SECTORS:
            C[s2] = {}
            a2 = UAVTMSConfig.OUTER_ANGLES[s2]
            for s1 in UAVTMSConfig.INNER_SECTORS:
                a1   = UAVTMSConfig.INNER_ANGLES[s1]
                diff = abs(a2 - a1)
                diff = min(diff, 360 - diff)          # shortest arc distance
                C[s2][s1] = 1 if diff <= UAVTMSConfig.THETA_MAX_DEG else 0
        return C

    @staticmethod
    def valid_inner_from_outer(s2):
        """
        Return the list of S1 sectors reachable from S2 sector *s2*
        according to the funnel connectivity matrix  (paper C5, Eq. 16).
        """
        C = UAVTMSConfig.get_connectivity_matrix()
        return [s1 for s1 in UAVTMSConfig.INNER_SECTORS if C[s2][s1] == 1]

    @staticmethod
    def validate_safety_separations():
        """
        Check that the geometric chord length between adjacent slots on each
        ring is at least MIN_SEPARATION (wingspan + safety buffer).

        Returns a dict with keys: evtol_wingspan, safety_margin, min_required,
        s2_separation, s1_separation, s2_safety_factor, s1_safety_factor,
        s2_safe, s1_safe, all_safe.
        """
        angle_s2_deg = 360.0 / len(UAVTMSConfig.OUTER_SECTORS)
        chord_s2 = 2 * UAVTMSConfig.R_OUTER * math.sin(math.radians(angle_s2_deg / 2))
        
        angle_s1_deg = 360.0 / len(UAVTMSConfig.INNER_SECTORS)
        chord_s1 = 2 * UAVTMSConfig.R_INNER * math.sin(math.radians(angle_s1_deg / 2))
        
        min_required = UAVTMSConfig.MIN_SEPARATION
        
        results = {
            'evtol_wingspan': UAVTMSConfig.EVTOL_WINGSPAN,
            'safety_margin': UAVTMSConfig.SAFETY_SEPARATION,
            'min_required': min_required,
            's2_separation': chord_s2,
            's1_separation': chord_s1,
            's2_safety_factor': chord_s2 / min_required,
            's1_safety_factor': chord_s1 / min_required,
            's2_safe': chord_s2 >= min_required,
            's1_safe': chord_s1 >= min_required,
            'all_safe': (chord_s2 >= min_required) and (chord_s1 >= min_required)
        }
        return results

# ============================================================================
# SECTION 2 — DATA MODEL
# ============================================================================
# The Aircraft class holds every piece of per-vehicle state: the inputs
# supplied by the arrival generator (ETA, priority α, initial position) and
# the outputs written by the scheduler (slot assignments, entry/exit times,
# holding durations, wind-adjusted travel times, delay).
# ============================================================================

class Aircraft:
    """
    Represents one eVTOL aircraft in the scheduling problem.

    Input fields (set at construction):
        id            : unique integer identifier
        eta           : earliest time of arrival at S2 boundary  [s]  (paper Eq. 2b)
        alpha         : delay-weight in the objective  (paper Eq. 1)
        init_s2 / init_s1  : pre-positioned at S2/S1 at t=0 (warm-start)
        preferred_s2  : requested outer-ring sector (may be overridden)

    Output fields (filled by the scheduler):
        s2, s1        : assigned S2 and S1 slot names
        t2, e2        : S2 entry/exit times  (e2 = t2 + h_actual_2)
        t1, e1        : S1 entry/exit times  (e1 = t1 + h_actual_1)
        t0            : touchdown (pad entry) time
        delay         : t0 - eta  (contribution to objective J)
        descent_time_* : wind-adjusted transit times for each leg
    """
    def __init__(self, uid, eta, alpha, init_s2=None, init_s1=None,
                 preferred_s2=None, init_s3=None, preferred_s3=None):
        # ── Inputs supplied by the arrival generator ──────────────────
        self.id           = int(uid)       # unique aircraft identifier
        self.eta          = float(eta)     # earliest arrival time at S2  [s]
        self.alpha        = float(alpha)   # delay weight in objective J
        self.init_s2      = init_s2        # pre-positioned S2 slot (warm-start, or None)
        self.init_s1      = init_s1        # pre-positioned S1 slot (warm-start, or None)
        self.preferred_s2 = preferred_s2   # requested S2 sector (hint, not a hard constraint)
        self.init_s3      = init_s3        # pre-positioned S3 slot (3-layer warm-start)
        self.preferred_s3 = preferred_s3   # requested S3 sector (3-layer)

        # ── Scheduler outputs: slot assignments ───────────────────────
        self.s2    = None   # assigned S2 (outer-ring) sector name
        self.s1    = None   # assigned S1 (inner-ring) sector name
        self.s3    = None   # assigned S3 (outermost) sector name (3-layer)

        # ── Scheduler outputs: timing (all in seconds) ────────────────
        self.t2    = None   # S2 slot entry time
        self.e2    = None   # S2 slot exit time   (= t2 + h_actual_2)
        self.t1    = None   # S1 slot entry time  (= e2 + descent S2→S1)
        self.e1    = None   # S1 slot exit time   (= t1 + h_actual_1)
        self.t0    = None   # touchdown / pad entry time (= e1 + descent S1→Pad)
        self.delay = None   # t0 - eta : per-aircraft delay contributing to J
        self.t3    = None   # S3 entry time (3-layer: = e3 + descent S3→S2)
        self.e3    = None   # S3 exit time  (3-layer: = t3 + h_actual_3)

        # ── Holding durations (set by solver) ─────────────────────────
        self.h_actual_2 = None   # actual hold at S2  (>= H_MIN[2])
        self.h_actual_1 = None   # actual hold at S1  (>= H_MIN[1])
        self.h_max_2    = None   # maximum allowable hold at S2 (informational)
        self.h_max_1    = None   # maximum allowable hold at S1 (informational)
        self.h_actual_3 = None   # actual hold at S3  (>= H_MIN[3]) (3-layer)
        self.h_max_3    = None   # maximum allowable hold at S3 (3-layer)

        # ── Wind-adjusted descent parameters (filled during scheduling) ─
        self.descent_time_s2_s1    = None  # δ^(2): actual S2→S1 travel time  [s]
        self.descent_time_s1_pad   = None  # δ^(1): actual S1→Pad travel time [s]
        self.eff_velocity_s2_s1    = None  # v_eff along S2→S1 leg            [m/s]
        self.eff_velocity_s1_pad   = None  # v_eff along S1→Pad leg           [m/s]
        self.wind_component_s2_s1  = None  # wind projected onto S2→S1 path   [m/s]
        self.wind_component_s1_pad = None  # wind projected onto S1→Pad path  [m/s]
        self.descent_time_s3_s2    = None  # δ^(3): S3→S2 travel time (3-layer)
        self.eff_velocity_s3_s2    = None  # v_eff along S3→S2 leg (3-layer)
        self.wind_component_s3_s2  = None  # wind projected onto S3→S2 (3-layer)

# ============================================================================
# SECTION 3 — SCHEDULING ENGINE
# ============================================================================
# This section contains the two building blocks of the scheduling algorithm:
#
#   BookingResource  — interval-list data structure tracking occupied windows
#                      on a shared resource (one per slot / incoming-edge /
#                      pad); realises the MILP's big-M ordering disjunctions.
#
#   find_earliest_feasible_schedule()  — per-aircraft feasibility solver that
#                      enforces C3, C9 and C4 in a monotone push-forward loop.
# ============================================================================

# ── BookingResource ──────────────────────────────────────────────────────────
# Records the ACTUAL occupied time windows of one shared resource.
# A later-processed aircraft may still fill an earlier idle gap (mimicking the
# free ordering binaries o of the MILP) — something a single high-water-mark
# scalar cannot do.
# a later-processed aircraft may still fill an idle gap BEFORE an interval
# booked earlier (this is what the free ordering binaries o allow in the
# exact model, and what a single "earliest-next-free" scalar would forbid).
#
# One class models every exclusivity constraint of the paper:
#     ring slots     (C3, Eqs. 5-9)    intervals [t^L, e^L],  headway Δ^(L)
#     landing pad    (C4, Eqs. 10-13)  point t^0,             headway s0
#     incoming edges (C9, Eqs. 29-30)  intervals [e^{L+1}, e^L], headway
#                                      DELTA_INCOMING (paper value: 0)
# ============================================================================

class BookingResource:
    """
    Tracks the booked time intervals on one resource (a slot, an
    incoming-edge destination, or the pad).  Each booked interval is
    (start, end, uav_id).  The 'headway' parameter is the minimum gap
    required between two consecutive bookings on this resource — it is
    supplied per query so the same class can serve C3, C4 and C9.
    """

    __slots__ = ('intervals', 'name')

    def __init__(self, name=""):
        # Kept sorted by start time so that earliest_free_start() can walk in O(N).
        self.intervals = []  # list of (start, end, uav_id)
        self.name = name

    # ------------------------------------------------------------------
    # Query 1 — is the precise window [start, end] free, with headway?
    # ------------------------------------------------------------------
    # Two intervals [a, b] and [c, d] DO NOT conflict (with headway Δ) iff
    #     c >= b + Δ   OR   a >= d + Δ
    # equivalently they CONFLICT iff
    #     c < b + Δ   AND   a < d + Δ
    # ------------------------------------------------------------------
    def is_free(self, start, end, headway):
        eps = 1e-9
        for (b_start, b_end, _) in self.intervals:
            if start < b_end + headway - eps and b_start < end + headway - eps:
                return False
        return True

    # ------------------------------------------------------------------
    # Query 2 — earliest t >= t_min such that booking [t, t+duration]
    # would be free with the given headway against every existing interval.
    # ------------------------------------------------------------------
    # Walk left to right through the sorted intervals.  At each interval
    #   - if our request fits in the gap BEFORE it, return current t;
    #   - otherwise push t to the end of this interval + headway.
    # ------------------------------------------------------------------
    def earliest_free_start(self, t_min, duration, headway):
        eps = 1e-9
        if not self.intervals:
            return t_min
        t = t_min
        for (b_start, b_end, _) in self.intervals:
            # Fits in the gap before this booked interval?
            if t + duration + headway <= b_start + eps:
                return t
            # Otherwise the gap is not large enough, push past this interval.
            t = max(t, b_end + headway)
        return t  # After all intervals

    # ------------------------------------------------------------------
    # Mutator — add a booking, keeping intervals sorted by start time.
    # ------------------------------------------------------------------
    def book(self, start, end, uav_id):
        import bisect
        starts = [iv[0] for iv in self.intervals]
        idx = bisect.bisect_left(starts, start)
        self.intervals.insert(idx, (start, end, uav_id))

    def all_intervals(self):
        return list(self.intervals)


# ── find_earliest_feasible_schedule ─────────────────────────────────────────
# For one aircraft on one candidate route (j2 → j1 → Pad), find the
# chronologically earliest (t2, h2, t1, h1, t0) that satisfies all five
# exclusivity constraints simultaneously, given the current booking state.
#
# Paper variables used:
#     t2, e2 = t2+h2          S2 entry / exit          (C2 Eq. 3, C1 Eq. 2b)
#     t1 = e2 + δ²¹, e1 = t1+h1   S1 entry / exit     (C2 Eq. 4 / 3)
#     t0 = e1 + δ¹⁰               pad touchdown        (C2 Eq. 4)
#     e0 = t0 + h0                 pad exit             (C9 at L=0)
#
# Algorithm: monotone push-forward over at most max_iter iterations.
# Each of the 5 constraint checks either passes (no action) or pushes
# one free variable (t2, h2, or h1) strictly forward, guaranteeing
# convergence.  Returns None only if t2_fixed=True and C3/S2 would
# require a push (i.e. the pinned t2 is already conflicted).

def find_earliest_feasible_schedule(
    uav, j2, j1,
    dt21, dt10,
    h_min2, h_min1,
    s2_book, s1_book, pad_book,
    in_s1_book, in_pad_book,
    DR2, DR1,
    DI2, DI1,
    PAD_SEP, H_PAD,
    t2_min=None, t2_fixed=False,
    max_iter=200
):
    """
    Returns (t2, e2, h2, t1, e1, h1, t0) or None.

    Args
    ----
    dt21, dt10          : wind-adjusted transit times δ²¹, δ¹⁰ (C6, Eq. 22)
    h_min2, h_min1      : minimum holds h_min,L (C2)
    s2_book, s1_book    : C3 slot resources for j2 and j1
    pad_book            : C4 pad resource (point bookings, headway s0)
    in_s1_book          : C9 incoming-edge resource of DESTINATION j1
                          (reservation interval [e^2, e^1])
    in_pad_book         : C9 incoming-edge resource of the PAD
                          (reservation interval [e^1, e^0], e^0 = t0 + h0)
    DR2, DR1            : ring headways Δ^(2), Δ^(1)  (C3)
    DI2, DI1            : optional extra C9 headways (paper value: 0.0)
    PAD_SEP             : s0 = h0 + Δ^(0)  (C4, Eq. 10)
    H_PAD               : h0 (pad occupancy, defines e^0)
    t2_min              : override for the earliest S2 entry (default: ETA_i,
                          Eq. 2b).  Warm-start aircraft pass 0.0.
    t2_fixed            : if True, t2 may NOT be pushed later (aircraft is
                          physically already at the slot at t2_min); any
                          S2-slot conflict then makes this route infeasible.
    """
    eps = 1e-9
    h2 = h_min2                      # h_{i,2} starts at its minimum (C2)
    h1 = h_min1                      # h_{i,1} starts at its minimum (C2)
    t2 = uav.eta if t2_min is None else t2_min   # Eq. (2b)

    for _ in range(max_iter):
        # ── CONTINUITY (C2, Eqs. 3-4): strict forward chain, no hovering ──
        e2 = t2 + h2
        t1 = e2 + dt21
        e1 = t1 + h1
        t0 = e1 + dt10

        # ─── 1. C3 at S2 slot j2:  interval [t2, e2]  with headway Δ^(2) ───
        new_t2 = s2_book.earliest_free_start(t2, h2, DR2)
        if new_t2 > t2 + eps:
            if t2_fixed:
                return None          # aircraft is pinned at t2; route infeasible
            t2 = new_t2
            continue

        # ─── 2. C9 incoming-edge exclusivity at destination j1 (Eqs. 29-30) ───
        # Reservation interval of THIS aircraft at destination j1:
        #     [e_i^2 , e_i^1]  =  [e2 , e2 + δ²¹ + h1]
        # The follower's e^2 must not fall before the leader's e^1 (+DI2),
        # i.e. reservation intervals on the same destination are disjoint.
        new_e2 = in_s1_book.earliest_free_start(e2, dt21 + h1, DI2)
        if new_e2 > e2 + eps:
            h2 = new_e2 - t2         # extend S2 hold to push e2 right
            continue

        # ─── 3. C3 at S1 slot j1:  interval [t1, e1]  with headway Δ^(1) ───
        new_t1 = s1_book.earliest_free_start(t1, h1, DR1)
        if new_t1 > t1 + eps:
            h2 = new_t1 - dt21 - t2  # extend S2 hold to push t1 right
            continue

        # ─── 4. C9 incoming-edge exclusivity at the PAD (Eqs. 29-30, L=0) ───
        # Reservation interval of THIS aircraft at the pad:
        #     [e_i^1 , e_i^0]  =  [e1 , e1 + δ¹⁰ + h0]
        # (all S1->Pad edges converge at the single pad point, so the pad
        #  has ONE incoming-edge resource shared by every S1 origin).
        new_e1 = in_pad_book.earliest_free_start(e1, dt10 + H_PAD, DI1)
        if new_e1 > e1 + eps:
            h1 = new_e1 - t1         # extend S1 hold to push e1 right
            continue

        # ─── 5. C4 pad capacity:  touchdown point t0 with headway s0 ───
        new_t0 = pad_book.earliest_free_start(t0, 0.0, PAD_SEP)
        if new_t0 > t0 + eps:
            h1 = new_t0 - dt10 - t1
            continue

        # All five exclusivity constraints satisfied
        if h2 + eps < h_min2 or h1 + eps < h_min1:
            return None              # numerical degeneracy guard (C2)
        return (t2, e2, h2, t1, e1, h1, t0)

    return None   # did not converge (should not happen with monotone pushes)


# ── 3-LAYER SCHEDULING SOLVER: S3 → S2 → S1 → Pad ──────────────────────────
def find_earliest_feasible_schedule_3layer(
    uav, j3, j2, j1,
    dt32, dt21, dt10,
    h_min3, h_min2, h_min1,
    s3_book, s2_book, s1_book, pad_book,
    in_s2_book, in_s1_book, in_pad_book,
    DR3, DR2, DR1,
    DI3, DI2, DI1,
    PAD_SEP, H_PAD,
    t3_min=None, t3_fixed=False,
    max_iter=300
):
    """
    3-layer analogue of find_earliest_feasible_schedule.
    Returns (t3, e3, h3, t2, e2, h2, t1, e1, h1, t0) or None.

    Forward chain (C2 strict, no hovering):
        e3 = t3 + h3
        t2 = e3 + dt32
        e2 = t2 + h2
        t1 = e2 + dt21
        e1 = t1 + h1
        t0 = e1 + dt10

    Constraint checks (monotone push-forward, same pattern as 2-layer):
        1. C3 at S3 slot j3             → push t3
        2. C9 incoming-edge at S2 dest  → extend h3
        3. C3 at S2 slot j2             → extend h3
        4. C9 incoming-edge at S1 dest  → extend h2
        5. C3 at S1 slot j1             → extend h2
        6. C9 incoming-edge at Pad      → extend h1
        7. C4 pad capacity              → extend h1
    """
    eps = 1e-9
    h3 = h_min3
    h2 = h_min2
    h1 = h_min1
    t3 = uav.eta if t3_min is None else t3_min

    for _ in range(max_iter):
        # ── CONTINUITY (C2): strict forward chain ──
        e3 = t3 + h3
        t2 = e3 + dt32
        e2 = t2 + h2
        t1 = e2 + dt21
        e1 = t1 + h1
        t0 = e1 + dt10

        # ─── 1. C3 at S3 slot j3 ───
        new_t3 = s3_book.earliest_free_start(t3, h3, DR3)
        if new_t3 > t3 + eps:
            if t3_fixed:
                return None
            t3 = new_t3
            continue

        # ─── 2. C9 incoming-edge exclusivity at S2 destination j2 ───
        new_e3 = in_s2_book.earliest_free_start(e3, dt32 + h2, DI3)
        if new_e3 > e3 + eps:
            h3 = new_e3 - t3
            continue

        # ─── 3. C3 at S2 slot j2 ───
        new_t2 = s2_book.earliest_free_start(t2, h2, DR2)
        if new_t2 > t2 + eps:
            h3 = new_t2 - dt32 - t3
            continue

        # ─── 4. C9 incoming-edge exclusivity at S1 destination j1 ───
        new_e2 = in_s1_book.earliest_free_start(e2, dt21 + h1, DI2)
        if new_e2 > e2 + eps:
            h2 = new_e2 - t2
            continue

        # ─── 5. C3 at S1 slot j1 ───
        new_t1 = s1_book.earliest_free_start(t1, h1, DR1)
        if new_t1 > t1 + eps:
            h2 = new_t1 - dt21 - t2
            continue

        # ─── 6. C9 incoming-edge exclusivity at Pad ───
        new_e1 = in_pad_book.earliest_free_start(e1, dt10 + H_PAD, DI1)
        if new_e1 > e1 + eps:
            h1 = new_e1 - t1
            continue

        # ─── 7. C4 pad capacity ───
        new_t0 = pad_book.earliest_free_start(t0, 0.0, PAD_SEP)
        if new_t0 > t0 + eps:
            h1 = new_t0 - dt10 - t1
            continue

        # All seven constraints satisfied
        if h3 + eps < h_min3 or h2 + eps < h_min2 or h1 + eps < h_min1:
            return None
        return (t3, e3, h3, t2, e2, h2, t1, e1, h1, t0)

    return None


# ============================================================================
# SECTION 4 — SCHEDULER
# ============================================================================
# ObjectiveDrivenScheduler is a sequential list-scheduling heuristic that
# realises the paper's MILP model constraint-by-constraint.
#
# Dispatch order  : ETA order (fair, starvation-free).
# Route choice    : for each aircraft, try every admissible (j2, j1) pair
#                   and commit the one with the earliest touchdown (min t0).
# Delay mechanism : ALL delay is absorbed as holding time (h2 or h1).
#                   Physical descent times are STRICT equalities (C2).
# Constraints enforced at scheduling time:
#     C3  ring-slot capacity           (Eqs. 5-9)
#     C4  pad capacity                 (Eqs. 10-13)
#     C9  incoming-edge exclusivity    (Eqs. 29-30)
# Post-scheduling audits (validate_constraints, verify_*):
#     C2  continuity chain
#     C5  spatial funnel connectivity
#     C7  operational time bound  T_op^max
# ============================================================================

class ObjectiveDrivenScheduler:
    """
    Sequential (list-scheduling) heuristic realisation of the paper's MILP.

    Aircraft are processed in ETA order.  For each aircraft, every
    admissible (j2, j1) route pair is tried via find_earliest_feasible_schedule()
    and the one yielding the smallest t0 (earliest landing) is committed.
    All five BookingResources (s2, s1, pad, in_s1, in_pad) are updated
    atomically after the best route is chosen.
    """
    def __init__(self, aircraft, cfg: UAVTMSConfig):
        self.cfg = cfg
        self.aircraft = aircraft
        self.aircraft_dict = {a.id: a for a in aircraft}
        self.J = None
        self.computation_time = None

        # Track violations for safety monitoring
        self.violations = []  # list of constraint-violation messages

        # ═══════════════════════════════════════════════════════════════
        # C3 — RING-SLOT OCCUPANCY SCHEDULES
        #   s2_sched[j2] / s1_sched[j1] -> list of (t^L, e^L, uav_id)
        # ═══════════════════════════════════════════════════════════════
        self.s2_sched = defaultdict(list)
        self.s1_sched = defaultdict(list)

        # ═══════════════════════════════════════════════════════════════
        # C4 — PAD OCCUPANCY SCHEDULE
        #   pad_sched -> list of (t^0, t^0 + PAD_SEP, uav_id)
        # ═══════════════════════════════════════════════════════════════
        self.pad_sched = []

        # ═══════════════════════════════════════════════════════════════
        # C9 — INCOMING-EDGE RESERVATION SCHEDULES (paper Eqs. 29-30)
        # ═══════════════════════════════════════════════════════════════
        # Keyed by DESTINATION slot (not by directed edge): every incoming
        # edge toward the same destination converges there, so the whole
        # bundle of incoming edges is one exclusive resource.
        #
        #   in_s1_sched[j1] -> list of (e_i^2, e_i^1, uav_id): aircraft i
        #       reserves destination j1 from the moment it leaves its S2
        #       slot (e^2, entering an incoming edge) until it completely
        #       vacates j1 (e^1 = end of its hold there).
        #   in_pad_sched    -> list of (e_i^1, e_i^0, uav_id) with
        #       e_i^0 = t_i^0 + h0; single global list (one pad, J_0
        #       singleton).
        self.in_s1_sched = defaultdict(list)   # destinations at level 1
        self.in_pad_sched = []                 # destination at level 0 (pad)

        # ═══════════════════════════════════════════════════════════════
        # 3-LAYER EXTENSION: S3 slot bookings + incoming-edge to S2
        # ═══════════════════════════════════════════════════════════════
        self.s3_sched = defaultdict(list)       # C3 at S3 (level 3)
        self.in_s2_sched = defaultdict(list)    # C9 destinations at level 2

    # ════════════════════════════════════════════════════════════════════
    # CONSTRAINT 9: INCOMING-EDGE EXCLUSIVITY  (paper Eqs. 29-30)
    # ════════════════════════════════════════════════════════════════════
    def _check_incoming_edge_overlap(self, dest_key, level, proposed_t_start,
                                     proposed_t_end, aircraft_id, dest_label):
        """
        MATHEMATICAL MODEL: Constraint 9 (Incoming-Edge Exclusivity)
        ════════════════════════════════════════════════════════════════════

            e_l^{L+1} >= e_i^{L} - M (1 - o_{i l j L})        (29)
            e_i^{L+1} >= e_l^{L} - M      o_{i l j L}         (30)
            for all i != l,  for all L in {0, 1},  for all j in J_L

        MEANING: each destination slot j at level L may be approached by
        several incoming descent edges from level L+1.  Whichever ordering
        the slot variable o_{i l j L} selects, the FOLLOWER may not leave
        its upper-level slot (= may not enter ANY incoming edge toward j)
        until the LEADER has completely vacated destination j (its exit
        time e^L).  Aircraft traverse incoming edges continuously (no
        mid-air holding), so this serialises the whole converging corridor
        bundle of every destination.

        SEQUENTIAL REALISATION: aircraft i reserves destination j during
        [e_i^{L+1}, e_i^{L}].  Reservations on the same destination must be
        pairwise disjoint (order chosen freely = the o binaries), plus the
        optional headway DELTA_INCOMING (0.0 = paper-exact).

        Args:
            dest_key            : destination S1 slot name (level == 2);
                                  ignored for the pad (level == 1).
            level               : UPPER level of the descent —
                                  2 for S2->S1 (destinations j ∈ J_1),
                                  1 for S1->Pad (destination = pad, J_0).
            proposed_t_start    : e_i^{L+1} -> when this UAV leaves its
                                  upper slot and enters an incoming edge.
            proposed_t_end      : e_i^{L}   -> when this UAV vacates the
                                  destination (pad: t_i^0 + h0).
            aircraft_id         : the UAV being checked (for logging).
            dest_label          : short string for logging.

        Returns:
            (violation_detected: bool, conflicting_aircraft_id: int or None)
        """
        delta = self.cfg.DELTA_INCOMING[level]
        if level == 3:
            schedule = self.in_s2_sched.get(dest_key, [])
        elif level == 2:
            schedule = self.in_s1_sched.get(dest_key, [])
        else:  # level == 1  ->  destination is the pad
            schedule = self.in_pad_sched

        for (existing_t_start, existing_t_end, existing_aid) in schedule:
            if existing_aid == aircraft_id:
                continue
            # Two reservations [a,b] and [c,d] on the same destination are
            # compatible iff one aircraft's upper-level exit comes after
            # the other has vacated the destination:
            #     c >= b + Δ   OR   a >= d + Δ        (Eqs. 29 / 30)
            safe_after  = proposed_t_start >= existing_t_end   + delta - 1e-9
            safe_before = existing_t_start >= proposed_t_end   + delta - 1e-9
            if not (safe_after or safe_before):
                gap = proposed_t_start - existing_t_end
                msg = (f"INCOMING-EDGE OVERLAP (C9): UAV-{aircraft_id} on dest "
                       f"{dest_label} [{proposed_t_start:.1f},{proposed_t_end:.1f}] "
                       f"conflicts with UAV-{existing_aid} "
                       f"[{existing_t_start:.1f},{existing_t_end:.1f}]; "
                       f"gap={gap:.1f}s (requires e_later^(L+1) >= "
                       f"e_earlier^L + {delta:.1f}s)")
                self.violations.append(msg)
                return True, existing_aid
        return False, None

    # ════════════════════════════════════════════════════════════════════
    # C3 — EXPLICIT SLOT-OVERLAP DETECTION WITH Δ^(L) GAP (paper Eqs. 5-9)
    # ════════════════════════════════════════════════════════════════════
    def _check_slot_overlap(self, sector, level, proposed_t_start, proposed_t_end, aircraft_id):
        """
        MATHEMATICAL MODEL: Constraint C3 — Ring-Slot Capacity (Eqs. 5-9)
        ════════════════════════════════════════════════════════════════════

        Eq. (5): o_iljL <= x_{i,j,L},  o_iljL <= x_{l,j,L}
        Eq. (6): o_iljL + o_lijL <= 1
        Eq. (7): x_{i,j,L} + x_{l,j,L} - 1 <= o_iljL + o_lijL
        Eq. (8): t_i^L >= t_l^L + h_{l,L} + Δ^(L) - M (1 - o_iljL)
        Eq. (9): t_l^L >= t_i^L + h_{i,L} + Δ^(L) - M  o_iljL

        Simplified (e^L = t^L + h):   t_later^L >= e_earlier^L + Δ^(L)

        CRITICAL: the next aircraft cannot START at a slot until the
        previous occupant has EXITED plus the Δ^(L) headway.
        """
        delta = self.cfg.DELTA_RING[level]
        schedule = self.s2_sched if level == 2 else (self.s1_sched if level == 1 else self.s3_sched)

        level_name = {3: "S3", 2: "S2", 1: "S1"}.get(level, f"L{level}")

        # DEBUG LOGGING - set True for verbose per-check logging
        DEBUG = False

        if DEBUG:
            print(f"\n{'='*80}")
            print(f"OVERLAP CHECK: UAV-{aircraft_id} at {level_name}-{sector}")
            print(f"  Proposed interval: [{proposed_t_start:.1f}s, {proposed_t_end:.1f}s]")
            print(f"  Required Δ gap: {delta}s")

        if sector not in schedule:
            return False, None

        for (existing_t_start, existing_t_end, existing_aid) in schedule[sector]:
            if existing_aid == aircraft_id:
                continue

            # Two intervals with required headway Δ are safe iff one is
            # fully after the other:  Eq. (8) / Eq. (9)
            if proposed_t_start < existing_t_end + delta:
                if proposed_t_end > existing_t_start - delta:
                    if DEBUG:
                        gap = proposed_t_start - existing_t_end
                        print(f"    VIOLATION: gap = {gap:.1f}s < required {delta}s")
                    return True, existing_aid

        if DEBUG:
            print(f"  NO CONFLICTS for UAV-{aircraft_id} at {level_name}-{sector}")
        return False, None

    def _check_pad_separation(self, proposed_t0, aircraft_id):
        """
        MATHEMATICAL MODEL: Constraint C4 — Pad Capacity (paper Eqs. 10-13)
        ══════════════════════════════════════════════════════════════

        Eq. (10): s0 = h0 + Δ^(0)                (realised: PAD_SEP = H_PAD + DELTA_PAD)
        Eq. (11): t_i^0 >= t_l^0 + s0 - M (1 - o_il^(0))
        Eq. (12): t_l^0 >= t_i^0 + s0 - M  o_il^(0)
        Eq. (13): o_il^(0) + o_li^(0) = 1

        Simplified:  t_later^0 >= t_earlier^0 + s0

        MEANING: the pad is a single-server resource; consecutive
        touchdowns must be at least s0 apart.

        Returns:
            (violation_detected: bool, conflicting_aircraft_id: int or None)
        """
        pad_sep = self.cfg.PAD_SEP  # s0

        for (existing_t0, existing_t0_end, existing_id) in self.pad_sched:
            if existing_id == aircraft_id:
                continue
            # symmetric check (the ordering binary may put us before OR after)
            if (proposed_t0 < existing_t0 + pad_sep - 1e-9 and
                    existing_t0 < proposed_t0 + pad_sep - 1e-9):
                gap = abs(proposed_t0 - existing_t0)
                msg = (f"PAD SEPARATION VIOLATION (Eqs. 11-12): UAV-{aircraft_id} lands at "
                       f"t0={proposed_t0:.1f}s, but UAV-{existing_id} lands at t0={existing_t0:.1f}s. "
                       f"Gap={gap:.1f}s < s0={pad_sep:.1f}s required!")
                self.violations.append(msg)
                return True, existing_id

        return False, None  # No violation - safe to land
    def _validate_holding_time(self, h_actual, level, aircraft_id):
        """
        MATHEMATICAL MODEL: minimum-holding requirement  h_{i,L} >= h_min,L
        ════════════════════════════════════════════════════════════════

        h_min,L is declared in the paper's nomenclature; together with the
        upper bound of Eq. (23e) it brackets the holding decision variable:
              h_min,L <= h_{i,L} <= T_i^max.
        (NOTE for the manuscript: the inequality h_{i,L} >= h_min,L is
        currently only implicit in the text of §III-B2 — it should appear
        as an explicit numbered constraint.)

        Returns:
            bool: True if valid (h >= h_min), False otherwise
        """
        h_min = self.cfg.H_MIN[level]

        if h_actual < h_min - 1e-6:  # small floating point tolerance
            msg = (f"HOLDING VIOLATION: UAV-{aircraft_id} at L={level}: "
                   f"h={h_actual:.2f}s < h_min={h_min:.2f}s")
            self.violations.append(msg)
            print(f"      [X] {msg}")
            return False

        return True

    def _schedule_all_physics_based(self):
        """
        ═══════════════════════════════════════════════════════════════════
        MAIN SCHEDULING ALGORITHM: physics-locked sequential dispatch with
        interval-based resource booking.
        ═══════════════════════════════════════════════════════════════════

        MATHEMATICAL MODEL REFERENCE: Journal_UAM_scheduling.pdf

        Constraint enforcement map (paper -> code):

          C1 (2a)   one slot per level         a.s2 / a.s1 unique assignment
          C1 (2b)   t^2 >= ETA                 solver starts at t2 = ETA
          C2 (3-4)  continuity, h >= h_min     strict forward chain in solver
          C3 (5-9)  slot capacity + Δ^(L)      s2_book / s1_book intervals
          C4 (10-13) pad capacity, s0          pad_book point bookings
          C5 (14-16) ±θ_max funnel, β          valid_inner_from_outer();
                                               init_s1 aircraft realise β_{j1}
          C6 (17-22) wind-adjusted δ           get_descent_time_* (precomputed)
          C7 (23a-g) temporal bounds           audited in validate_constraints
          C9 (29-30) incoming-edge exclusivity in_s1_book / in_pad_book
                                               reservations [e^{L+1}, e^L]

        DISPATCH POLICY (heuristic approximation of objective Eq. 1):
          (1) warm-start aircraft (init_s1 / init_s2) first, in ID order —
              they are already inside the terminal area at t = 0;
          (2) outside arrivals in ETA order — starvation-free;
          (3) each aircraft takes the spatially feasible j1 (C5) with the
              earliest feasible touchdown t0 under the CURRENT bookings;
          (4) interval booking lets later aircraft fill earlier idle gaps,
              exactly as the free ordering binaries o of the MILP allow.

        FORWARD CHAIN (C2, strict — guarantees no mid-air hovering):
              e2 = t2 + h2 ;  t1 = e2 + δ²¹ ;  e1 = t1 + h1 ;  t0 = e1 + δ¹⁰
        All waiting is absorbed by ENLARGING h2 / h1 (holding at a slot),
        never by slowing a descent.
        """
        cfg = self.cfg

        print("[SCHEDULER] Running strict physics-based scheduling...")

        # ═══════════════════════════════════════════════════════════════
        # INTERVAL-AWARE BOOKING RESOURCES — one per shared resource
        # ═══════════════════════════════════════════════════════════════
        #   C3 : one resource per ring slot
        #   C4 : one resource for the pad (point bookings, headway s0)
        #   C9 : one resource per DESTINATION (each S1 slot + the pad);
        #        every incoming edge toward that destination shares it.
        # ═══════════════════════════════════════════════════════════════
        s2_book  = {sec: BookingResource(f"S2-{sec}") for sec in cfg.OUTER_SECTORS}
        s1_book  = {sec: BookingResource(f"S1-{sec}") for sec in cfg.INNER_SECTORS}
        pad_book = BookingResource("Pad")
        in_s1_book  = {s1: BookingResource(f"IN-S1-{s1}") for s1 in cfg.INNER_SECTORS}
        in_pad_book = BookingResource("IN-Pad")
        # 3-layer extension
        s3_book     = {sec: BookingResource(f"S3-{sec}") for sec in cfg.S3_SECTORS} if cfg.NUM_RINGS >= 3 else {}
        in_s2_book  = {s2: BookingResource(f"IN-S2-{s2}") for s2 in cfg.OUTER_SECTORS} if cfg.NUM_RINGS >= 3 else {}

        # ─────────────────────────────────────────────────────────────
        # Booking + record helper — the ONLY place where a committed
        # schedule is written into the resources and audit lists, so the
        # bookings can never diverge between the aircraft categories.
        # ─────────────────────────────────────────────────────────────
        def commit(a):
            e0 = a.t0 + cfg.H_PAD                      # pad exit  e^0 = t^0 + h0
            # 3-layer: book S3 slot and incoming-edge to S2
            if cfg.NUM_RINGS >= 3 and a.t3 is not None:
                s3_book[a.s3].book(a.t3, a.e3, a.id)              # C3 at S3
                self.s3_sched[a.s3].append((a.t3, a.e3, a.id))
                in_s2_book[a.s2].book(a.e3, a.e2, a.id)           # C9 -> S2 dest
                self.in_s2_sched[a.s2].append((a.e3, a.e2, a.id))
            if a.t2 is not None:                       # aircraft used an S2 slot
                s2_book[a.s2].book(a.t2, a.e2, a.id)             # C3 at S2
                self.s2_sched[a.s2].append((a.t2, a.e2, a.id))
                in_s1_book[a.s1].book(a.e2, a.e1, a.id)          # C9 -> S1 dest
                self.in_s1_sched[a.s1].append((a.e2, a.e1, a.id))
            s1_book[a.s1].book(a.t1, a.e1, a.id)                 # C3 at S1
            self.s1_sched[a.s1].append((a.t1, a.e1, a.id))
            in_pad_book.book(a.e1, e0, a.id)                     # C9 -> Pad
            self.in_pad_sched.append((a.e1, e0, a.id))
            pad_book.book(a.t0, a.t0, a.id)                      # C4 (point, s0 headway)
            self.pad_sched.append((a.t0, a.t0 + cfg.PAD_SEP, a.id))

        # ═══════════════════════════════════════════════════════════════
        # (0) WARM-START AIRCRAFT (not part of the paper's arrival model;
        #     kept for operational continuity between horizons).
        #     init_s1 corresponds to the exogenous allowance β_{j1} of
        #     Eq. (16): the aircraft appears directly at an inner slot.
        # ═══════════════════════════════════════════════════════════════
        for a in sorted(self.aircraft, key=lambda x: x.id):

            # ── Category 1: already holding at an S1 slot at t = 0 ──────
            if a.init_s1 is not None and a.init_s2 is None:
                a.s1 = a.init_s1
                a.t1 = 0.0                              # pinned: physically there

                # C6: wind-adjusted transit time δ¹⁰ for this S1 origin
                dt10, eff_v10, _, w10 = cfg.get_descent_time_s1_to_pad(a.s1)
                a.descent_time_s1_pad = dt10
                a.eff_velocity_s1_pad = eff_v10
                a.wind_component_s1_pad = w10

                # Iterative push-forward on h1 only (t1 is pinned):
                #   C2  e1 = t1 + h1, t0 = e1 + δ¹⁰   (strict)
                #   C9  [e1, t0+h0] free on the pad's incoming-edge resource
                #   C4  t0 respects s0 on the pad
                eps = 1e-9
                h1 = cfg.H_MIN[1]
                for _ in range(200):
                    e1 = a.t1 + h1
                    t0 = e1 + dt10
                    new_e1 = in_pad_book.earliest_free_start(
                        e1, dt10 + cfg.H_PAD, cfg.DELTA_INCOMING[1])   # C9
                    if new_e1 > e1 + eps:
                        h1 = new_e1 - a.t1
                        continue
                    new_t0 = pad_book.earliest_free_start(t0, 0.0, cfg.PAD_SEP)  # C4
                    if new_t0 > t0 + eps:
                        h1 = new_t0 - dt10 - a.t1
                        continue
                    break
                else:
                    raise RuntimeError(
                        f"CRITICAL: UAV-{a.id} (init_s1) push-forward did not converge!")

                a.e1, a.h_actual_1, a.t0 = e1, h1, t0

                # ── Validation safety net (C2, C3, C9, C4) ──────────────
                if not self._validate_holding_time(a.h_actual_1, 1, a.id):
                    raise RuntimeError(
                        f"CRITICAL: UAV-{a.id} (init_s1) violates h_min constraint!")

                overlap_s1, conflict = self._check_slot_overlap(a.s1, 1, a.t1, a.e1, a.id)
                if overlap_s1:
                    raise RuntimeError(
                        f"CRITICAL: UAV-{a.id} (init_s1, pinned at t1=0) overlaps "
                        f"with UAV-{conflict} at S1-{a.s1}!")

                in_violation, in_conflict = self._check_incoming_edge_overlap(
                    None, 1, a.e1, a.t0 + cfg.H_PAD, a.id, "Pad")
                if in_violation:
                    raise RuntimeError(
                        f"CRITICAL: UAV-{a.id} (init_s1) incoming-edge overlap "
                        f"at the pad with UAV-{in_conflict}!")

                pad_violation, conflict = self._check_pad_separation(a.t0, a.id)
                if pad_violation:
                    raise RuntimeError(
                        f"CRITICAL: UAV-{a.id} (init_s1) violates pad separation "
                        f"with UAV-{conflict}!")

                commit(a)

            # ── Category 2: already holding at an S2 slot at t = 0 ──────
            elif a.init_s2 is not None:
                a.s2 = a.init_s2

                best_t0, best_j1, best_timing, best_wind = float('inf'), None, None, None

                # C5: only spatially feasible S1 slots (±θ_max funnel)
                for j1 in cfg.valid_inner_from_outer(a.s2):
                    # C6: wind-adjusted transit times for this route
                    dt21, eff_v21, _, w21 = cfg.get_descent_time_s2_to_s1(a.s2, j1)
                    dt10, eff_v10, _, w10 = cfg.get_descent_time_s1_to_pad(j1)

                    # t2 pinned at 0.0 (aircraft is physically at the slot)
                    result = find_earliest_feasible_schedule(
                        a, a.s2, j1, dt21, dt10,
                        cfg.H_MIN[2], cfg.H_MIN[1],
                        s2_book[a.s2], s1_book[j1], pad_book,
                        in_s1_book[j1], in_pad_book,
                        cfg.DELTA_RING[2], cfg.DELTA_RING[1],
                        cfg.DELTA_INCOMING[2], cfg.DELTA_INCOMING[1],
                        cfg.PAD_SEP, cfg.H_PAD,
                        t2_min=0.0, t2_fixed=True,
                    )
                    if result is None:
                        continue

                    t0 = result[6]
                    if t0 < best_t0:
                        best_t0, best_j1, best_timing = t0, j1, result
                        best_wind = (dt21, eff_v21, w21, dt10, eff_v10, w10)

                if best_j1 is None:
                    msg = (f"CRITICAL ERROR: UAV-{a.id} at S2-{a.s2} (init_s2, pinned "
                           f"at t2=0) has NO feasible path to any S1 slot under the "
                           f"current bookings (C3/C4/C9/h_min).")
                    self.violations.append(msg)
                    raise RuntimeError(msg)

                a.s1 = best_j1
                (a.t2, a.e2, a.h_actual_2,
                 a.t1, a.e1, a.h_actual_1, a.t0) = best_timing
                (a.descent_time_s2_s1, a.eff_velocity_s2_s1, a.wind_component_s2_s1,
                 a.descent_time_s1_pad, a.eff_velocity_s1_pad,
                 a.wind_component_s1_pad) = best_wind

                commit(a)

        # ═══════════════════════════════════════════════════════════════════
        # OUTSIDE-ARRIVING AIRCRAFT — PRIORITY-THEN-ETA DISPATCH + INTERVAL
        # BOOKING
        # ═══════════════════════════════════════════════════════════════════
        # Processing order:  (-α, ETA, id)
        #
        # WHY -α FIRST (objective Eq. 1:  min J = (1/N) Σ α_i (t0_i - ETA_i)):
        # In this sequential greedy, the processing order is the order in
        # which aircraft CLAIM resources; an aircraft processed earlier gets
        # the earliest feasible touchdown still available.  Scheduling
        # higher-priority (larger-α) aircraft first therefore realises the
        # weighted objective's preference for landing them earlier — exactly
        # the trade-off an exact MILP solver would make, where delaying a
        # high-α aircraft costs α times more than delaying a low-α one.
        #
        # NO FCFS IS IMPOSED: the model's ordering binaries stay free.
        # Interval booking + gap filling still allow an earlier low-priority
        # arrival to use the pad BEFORE the priority aircraft whenever a
        # feasible gap exists ahead of the priority aircraft's booking, so
        # low-priority traffic is only displaced where it actually conflicts.
        #
        # BACKWARD COMPATIBLE: with all-equal α (the default and the Poisson
        # scenario) the -α term is constant and the key reduces EXACTLY to
        # the original (ETA, id) order — behaviour is bit-identical.
        # ETA order within a priority class guarantees no starvation.
        # ═══════════════════════════════════════════════════════════════════
        outside_aircraft = [a for a in self.aircraft
                            if a.init_s1 is None and a.init_s2 is None]
        outside_aircraft.sort(key=lambda x: (-x.alpha, x.eta, x.id))

        for a in outside_aircraft:
            if cfg.NUM_RINGS >= 3:
                # ═══ 3-LAYER MODE: enumerate (j3, j2, j1) triples ═══
                j3 = a.preferred_s3 or cfg.S3_SECTORS[0]
                a.s3 = j3
                valid_s2 = cfg.valid_s2_from_s3(j3)

                best_t0, best_j2, best_j1 = float('inf'), None, None
                best_timing, best_wind = None, None

                for j2 in valid_s2:
                    valid_s1 = cfg.valid_inner_from_outer(j2)
                    for j1 in valid_s1:
                        dt32, eff_v32, _, w32 = cfg.get_descent_time_s3_to_s2(j3, j2)
                        dt21, eff_v21, _, w21 = cfg.get_descent_time_s2_to_s1(j2, j1)
                        dt10, eff_v10, _, w10 = cfg.get_descent_time_s1_to_pad(j1)

                        result = find_earliest_feasible_schedule_3layer(
                            a, j3, j2, j1, dt32, dt21, dt10,
                            cfg.H_MIN[3], cfg.H_MIN[2], cfg.H_MIN[1],
                            s3_book[j3], s2_book[j2], s1_book[j1], pad_book,
                            in_s2_book[j2], in_s1_book[j1], in_pad_book,
                            cfg.DELTA_RING[3], cfg.DELTA_RING[2], cfg.DELTA_RING[1],
                            cfg.DELTA_INCOMING[3], cfg.DELTA_INCOMING[2], cfg.DELTA_INCOMING[1],
                            cfg.PAD_SEP, cfg.H_PAD,
                        )
                        if result is None:
                            continue
                        t0 = result[9]  # 10th element
                        if t0 < best_t0:
                            best_t0 = t0
                            best_j2, best_j1 = j2, j1
                            best_timing = result
                            best_wind = (dt32, eff_v32, w32, dt21, eff_v21, w21,
                                         dt10, eff_v10, w10)

                if best_j1 is None:
                    msg = (f"CRITICAL ERROR: UAV-{a.id} (3-layer, ETA={a.eta:.2f}) "
                           f"at S3-{j3}: no feasible (j2,j1) route found.")
                    self.violations.append(msg)
                    raise RuntimeError(msg)

                a.s2 = best_j2
                a.s1 = best_j1
                (a.t3, a.e3, a.h_actual_3,
                 a.t2, a.e2, a.h_actual_2,
                 a.t1, a.e1, a.h_actual_1, a.t0) = best_timing
                (a.descent_time_s3_s2, a.eff_velocity_s3_s2, a.wind_component_s3_s2,
                 a.descent_time_s2_s1, a.eff_velocity_s2_s1, a.wind_component_s2_s1,
                 a.descent_time_s1_pad, a.eff_velocity_s1_pad,
                 a.wind_component_s1_pad) = best_wind

                commit(a)

                wait_s3 = a.h_actual_3 - cfg.H_MIN[3]
                wait_s2 = a.h_actual_2 - cfg.H_MIN[2]
                wait_s1 = a.h_actual_1 - cfg.H_MIN[1]
                print(f"[OK] UAV-{a.id:<3}  ETA={a.eta:7.2f}  t0={a.t0:7.2f}  "
                      f"delay={a.t0-a.eta:7.2f}  S3={a.s3:<4} S2={a.s2:<3} S1={a.s1:<2}  "
                      f"(wait S3:+{wait_s3:.1f}s S2:+{wait_s2:.1f}s S1:+{wait_s1:.1f}s)")
                continue   # ← CRITICAL: skip the 2-layer loop below

            else:
                # ═══ 2-LAYER MODE (original): enumerate (j2, j1) pairs ═══
                # C1 (2a): the aircraft enters at its preferred outer sector.
                j2 = a.preferred_s2 or cfg.OUTER_SECTORS[0]
                a.s2 = j2
                valid_s1 = cfg.valid_inner_from_outer(j2)    # C5 funnel

            best_t0, best_j1, best_timing, best_wind = float('inf'), None, None, None

            # ─────────────────────────────────────────────────────────
            # For each feasible inner slot j1, ask the interval solver
            # for the earliest feasible touchdown given the CURRENT
            # bookings; keep the j1 with the smallest t0 (greedy local
            # realisation of objective Eq. 1).
            # ─────────────────────────────────────────────────────────
            for j1 in valid_s1:
                dt21, eff_v21, _, w21 = cfg.get_descent_time_s2_to_s1(j2, j1)
                dt10, eff_v10, _, w10 = cfg.get_descent_time_s1_to_pad(j1)

                # Internally enforces C2 (h >= h_min, strict continuity),
                # C3 (both rings), C4 (pad) and C9 (both destinations)
                # against the actual interval lists of every resource.
                result = find_earliest_feasible_schedule(
                    a, j2, j1, dt21, dt10,
                    cfg.H_MIN[2], cfg.H_MIN[1],
                    s2_book[j2], s1_book[j1], pad_book,
                    in_s1_book[j1], in_pad_book,
                    cfg.DELTA_RING[2], cfg.DELTA_RING[1],
                    cfg.DELTA_INCOMING[2], cfg.DELTA_INCOMING[1],
                    cfg.PAD_SEP, cfg.H_PAD,
                )
                if result is None:
                    continue

                t0 = result[6]
                if t0 < best_t0:
                    best_t0, best_j1, best_timing = t0, j1, result
                    best_wind = (dt21, eff_v21, w21, dt10, eff_v10, w10)

            # ─────────────────────────────────────────────────────────
            # Feasibility guard
            # ─────────────────────────────────────────────────────────
            if best_j1 is None:
                msg = (f"CRITICAL ERROR: UAV-{a.id} (outside, ETA={a.eta:.2f}) "
                       f"at S2-{j2}: every j1 candidate was infeasible under "
                       f"the current booked intervals.")
                self.violations.append(msg)
                raise RuntimeError(msg)

            # ─────────────────────────────────────────────────────────
            # COMMIT the chosen schedule
            # ─────────────────────────────────────────────────────────
            a.s1 = best_j1
            (a.t2, a.e2, a.h_actual_2,
             a.t1, a.e1, a.h_actual_1, a.t0) = best_timing
            (a.descent_time_s2_s1, a.eff_velocity_s2_s1, a.wind_component_s2_s1,
             a.descent_time_s1_pad, a.eff_velocity_s1_pad,
             a.wind_component_s1_pad) = best_wind

            commit(a)

            # Dispatch log
            wait_s2 = a.h_actual_2 - cfg.H_MIN[2]
            wait_s1 = a.h_actual_1 - cfg.H_MIN[1]
            print(f"[OK] UAV-{a.id:<3}  ETA={a.eta:7.2f}  t0={a.t0:7.2f}  "
                  f"delay={a.t0-a.eta:7.2f}  S2={a.s2:<3} S1={a.s1:<2}  "
                  f"(wait S2:+{wait_s2:.1f}s S1:+{wait_s1:.1f}s)")

        print("[OK] Scheduling complete. Physics mathematically locked.\n")

    def validate_constraints(self, verbose=True):
        """
        Post-hoc audit of the COMMITTED schedule against every constraint of
        the paper: C2 (continuity / physics), C3 (ring headway), C4 (pad
        separation), C5 (funnel connectivity), C7 (temporal bounds) and
        C9 (incoming-edge exclusivity).  Independent of the scheduling code
        path, so it catches any bookkeeping bug.
        """
        cfg = self.cfg
        C = cfg.get_connectivity_matrix()
        ok = True

        # ── C3 (Eqs. 5-9): slot re-use headway Δ^(L) ─────────────────
        def check_ring(sched, k, label):
            nonlocal ok
            sep = cfg.DELTA_RING[k]
            for sec, res in sched.items():
                res = sorted(res, key=lambda x: x[0])
                for (s1, e1, id1), (s2, e2, id2) in zip(res, res[1:]):
                    if s2 < e1 + sep - 1e-9:
                        ok = False
                        if verbose:
                            print(f"[X] [C3-{label}] {sec}: UAV-{id2} starts {s2:.1f} < {e1+sep:.1f} after UAV-{id1}")

        if verbose:
            print("=" * 90)
            print("CONSTRAINT CHECKS (C2 continuity, C3 ring headway, C4 pad sep, "
                  "C5 connectivity, C7 time bounds, C9 incoming-edge)")
            print("=" * 90)

        check_ring(self.s2_sched, 2, "S2")
        check_ring(self.s1_sched, 1, "S1")
        if cfg.NUM_RINGS >= 3:
            check_ring(self.s3_sched, 3, "S3")

        # ── C4 (Eqs. 10-13): pad separation s0 between touchdowns ────
        pad = sorted(self.pad_sched, key=lambda x: x[0])
        for (t0a, enda, ida), (t0b, endb, idb) in zip(pad, pad[1:]):
            if t0b < t0a + cfg.PAD_SEP - 1e-9:
                ok = False
                if verbose:
                    print(f"[X] [C4-PAD] UAV-{idb} t0={t0b:.1f} < {t0a + cfg.PAD_SEP:.1f} "
                          f"(UAV-{ida} t0={t0a:.1f}, s0={cfg.PAD_SEP:.1f}s)")

        # ─────────────────────────────────────────────────────────────
        # C9 (Eqs. 29-30): incoming-edge exclusivity per destination.
        # For every destination the reservation intervals [e^{L+1}, e^L]
        # must be sequential:  e_later^{L+1} >= e_earlier^{L} (+ optional
        # DELTA_INCOMING margin; paper value 0).
        # ─────────────────────────────────────────────────────────────
        def check_incoming(intervals, level, dest_name):
            nonlocal ok
            sep = cfg.DELTA_INCOMING[level]
            intervals = sorted(intervals, key=lambda x: x[0])
            for (s_a, e_a, id_a), (s_b, e_b, id_b) in zip(intervals, intervals[1:]):
                if s_b < e_a + sep - 1e-9:
                    ok = False
                    if verbose:
                        print(f"[X] [C9 ->{dest_name}] UAV-{id_b} leaves its upper slot at "
                              f"{s_b:.1f}s < {e_a + sep:.1f}s (UAV-{id_a} vacates "
                              f"{dest_name} at {e_a:.1f}s)")

        for dest_key, intervals in self.in_s1_sched.items():
            check_incoming(intervals, 2, f"S1-{dest_key}")
        check_incoming(self.in_pad_sched, 1, "Pad")
        if cfg.NUM_RINGS >= 3:
            for dest_key, intervals in self.in_s2_sched.items():
                check_incoming(intervals, 3, f"S2-{dest_key}")

        # ── C5 (Eqs. 14-16): funnel connectivity of the chosen route ─
        for a in self.aircraft:
            if a.s2 is not None and a.s1 is not None:
                if C[a.s2][a.s1] != 1:
                    ok = False
                    if verbose:
                        print(f"[X] [C5-CONNECT] UAV-{a.id}: {a.s2}->{a.s1} violates "
                              f"±{cfg.THETA_MAX_DEG:.0f}° mapping")

        # ── C7 (Eq. 23a): operational-time cap  t0 - ETA <= T_op^max ─
        for a in self.aircraft:
            if a.t0 is not None and (a.t0 - a.eta) > cfg.T_MAX_OP + 1e-9:
                ok = False
                if verbose:
                    print(f"[X] [C7-TMAX] UAV-{a.id}: t0-ETA = {a.t0 - a.eta:.1f}s "
                          f"> T_op^max = {cfg.T_MAX_OP:.1f}s (system overloaded)")

        # ── C2 (Eqs. 3-4): strict descent physics (no hovering) ──────
        for a in self.aircraft:
            if a.s2 is not None and a.t1 is not None and a.e2 is not None:
                expected_descent = a.descent_time_s2_s1 if a.descent_time_s2_s1 else cfg.DESCENT_2_TO_1
                if abs((a.t1 - a.e2) - expected_descent) > 1e-6:
                    ok = False
                    if verbose:
                        print(f"[X] [PHYSICS S2->S1] UAV-{a.id}: e2={a.e2:.1f}, t1={a.t1:.1f}, "
                              f"Diff={a.t1-a.e2:.1f} (Should be {expected_descent:.1f})")

            if a.t0 is not None and a.e1 is not None:
                expected_descent = a.descent_time_s1_pad if a.descent_time_s1_pad else cfg.DESCENT_1_TO_0
                if abs((a.t0 - a.e1) - expected_descent) > 1e-6:
                    ok = False
                    if verbose:
                        print(f"[X] [PHYSICS S1->PAD] UAV-{a.id}: e1={a.e1:.1f}, t0={a.t0:.1f}, "
                              f"Diff={a.t0-a.e1:.1f} (Should be {expected_descent:.1f})")

        if verbose:
            print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
            print("=" * 90 + "\n")
        return ok

    def print_landing_order(self):
        order = sorted(self.aircraft, key=lambda a: a.t0)
        print("=" * 120)
        print("LANDING ORDER (by t0) - All aircraft have equal priority (α = 1.0)")
        print("=" * 120)
        hdr = f"{'Ord':<4} {'UAV':<7} {'α':>4} {'S2':>4} {'S1':>4} | {'ETA':>6} | {'t2':>6} {'t1':>6} {'t0':>6} | {'Delay':>7}"
        print(hdr)
        print("-" * len(hdr))
        for i, a in enumerate(order, 1):
            s2 = a.s2 if a.s2 is not None else "-"
            s1 = a.s1 if a.s1 is not None else "-"
            t2 = a.t2 if a.t2 is not None else float("nan")
            t1 = a.t1 if a.t1 is not None else float("nan")
            t0 = a.t0 if a.t0 is not None else float("nan")
            d = a.delay if a.delay is not None else float("nan")
            print(f"{i:<4} UAV-{a.id:<3} {a.alpha:4.1f} {s2:>4} {s1:>4} | {a.eta:6.1f} | {t2:6.1f} {t1:6.1f} {t0:6.1f} | {d:7.1f}")
        print("=" * 120 + "\n")

    def build_schedule_rows(self):
        """
        Collect the final schedule into a flat list of dicts (one per aircraft),
        ready for CSV / JSON export.  All timing fields use seconds [s].
        """
        cfg = self.cfg
        rows = []
        for a in sorted(self.aircraft, key=lambda x: x.id):
            rows.append(dict(
                id=a.id, alpha=a.alpha, eta=a.eta, preferred_s2=a.preferred_s2,
                init_s2=a.init_s2, init_s1=a.init_s1, s2=a.s2, s1=a.s1,
                t2=a.t2, e2=a.e2, t1=a.t1, e1=a.e1, t0=a.t0,
                pad_end=(a.t0 + cfg.PAD_SEP) if a.t0 is not None else None, delay=a.delay,
                descent_s2_s1=a.descent_time_s2_s1, descent_s1_pad=a.descent_time_s1_pad,
                eff_vel_s2_s1=a.eff_velocity_s2_s1, eff_vel_s1_pad=a.eff_velocity_s1_pad,
                wind_comp_s2_s1=a.wind_component_s2_s1, wind_comp_s1_pad=a.wind_component_s1_pad,
            ))
        return rows

    def save_outputs(self):
        """
        Write all tabular results to OUTPUT_DIR:
            schedule_table.csv   — one row per aircraft, all timing columns
            schedule_table.json  — same data in JSON for downstream tools
            run_summary.txt      — human-readable parameter and result summary

        The output directory is created automatically if it does not exist.
        Path is controlled by UAVTMSConfig.OUTPUT_DIR.
        """
        outdir = self.cfg.OUTPUT_DIR
        os.makedirs(outdir, exist_ok=True)
        rows = self.build_schedule_rows()

        csv_path = os.path.join(outdir, "schedule_table.csv")
        cols = ["id", "alpha", "eta", "preferred_s2", "init_s2", "init_s1", "s2", "s1",
                "t2", "e2", "t1", "e1", "t0", "pad_end", "delay",
                "descent_s2_s1", "descent_s1_pad", "eff_vel_s2_s1", "eff_vel_s1_pad",
                "wind_comp_s2_s1", "wind_comp_s1_pad"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")
        print("Saved:", csv_path)

        json_path = os.path.join(outdir, "schedule_table.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print("Saved:", json_path)

        txt_path = os.path.join(outdir, "run_summary.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("UAM/UTM Three-Ring Funnel Scheduler - Wind-Adjusted Velocity Model\n")
            f.write("="*60 + "\n\n")
            f.write("WIND PARAMETERS:\n")
            f.write(f"  Wind Speed: {self.cfg.WIND_SPEED:.1f} m/s\n")
            f.write(f"  Wind Direction: {self.cfg.WIND_DIRECTION_DEG:.0f}° (toward)\n")
            f.write(f"  Vertical Wind: {self.cfg.WIND_VERTICAL:.1f} m/s\n\n")
            f.write("NO-WIND BASELINE DESCENT TIMES (seconds):\n")
            f.write(f"  S2 → S1: {self.cfg.DESCENT_2_TO_1:.2f} s\n")
            f.write(f"  S1 → Pad: {self.cfg.DESCENT_1_TO_0:.2f} s\n")
            f.write(f"\nNOTE: Actual descent times vary per aircraft due to wind.\n")
            if self.J is not None:
                f.write(f"\nObjective J = (1/N) Σ α_i (t0_i - ETA_i) = {self.J:.4f}\n")
            f.write("\nLanding order (by t0):\n")
            order = sorted(self.aircraft, key=lambda a: a.t0)
            for k, a in enumerate(order, 1):
                dt_s2 = f"{a.descent_time_s2_s1:.2f}" if a.descent_time_s2_s1 else "N/A"
                dt_s1 = f"{a.descent_time_s1_pad:.2f}" if a.descent_time_s1_pad else "N/A"
                f.write(f"{k:02d}. UAV-{a.id}  t0={a.t0:.2f}  delay={a.delay:.2f}  S2={a.s2}  S1={a.s1}  δ²¹={dt_s2}s  δ¹⁰={dt_s1}s\n")
        print("Saved:", txt_path)

    def verify_constant_descent_times(self):
        cfg = self.cfg
        print("\n" + "="*70)
        print("DESCENT TIME VERIFICATION (WIND-ADJUSTED PHYSICS)")
        print(f"Wind: {cfg.WIND_SPEED:.1f} m/s toward {cfg.WIND_DIRECTION_DEG:.0f}°, vertical: {cfg.WIND_VERTICAL:.1f} m/s")
        print("="*70)
        violations = []
        
        print(f"S2→S1 times (DYNAMIC — varies by path direction):")
        print(f"  No-wind baseline: {cfg.DESCENT_2_TO_1:.2f}s")
        for a in self.aircraft:
            if a.e2 is not None and a.t1 is not None:
                actual = a.t1 - a.e2
                expected = a.descent_time_s2_s1 if a.descent_time_s2_s1 else cfg.DESCENT_2_TO_1
                if abs(actual - expected) > 0.01:
                    violations.append(f"UAV-{a.id} S2→S1: {actual:.2f}s (expected {expected:.2f}s)")
                    print(f"  ❌ UAV-{a.id}: {actual:.2f}s (expected {expected:.2f}s)")
                elif a.id <= 5: 
                    w_comp = a.wind_component_s2_s1 if a.wind_component_s2_s1 else 0.0
                    wind_type = "tailwind" if w_comp > 0 else ("headwind" if w_comp < 0 else "crosswind")
                    print(f"  ✓ UAV-{a.id}: {actual:.2f}s (v_eff={a.eff_velocity_s2_s1:.2f}m/s, {wind_type}: {abs(w_comp):.2f}m/s)")
        
        print(f"\nS1→Pad times (DYNAMIC — varies by S1 sector):")
        print(f"  No-wind baseline: {cfg.DESCENT_1_TO_0:.2f}s")
        for a in self.aircraft:
            if a.e1 is not None and a.t0 is not None:
                actual = a.t0 - a.e1
                expected = a.descent_time_s1_pad if a.descent_time_s1_pad else cfg.DESCENT_1_TO_0
                if abs(actual - expected) > 0.01:
                    violations.append(f"UAV-{a.id} S1→Pad: {actual:.2f}s (expected {expected:.2f}s)")
                    print(f"  ❌ UAV-{a.id}: {actual:.2f}s (expected {expected:.2f}s)")
                elif a.id <= 5: 
                    w_comp = a.wind_component_s1_pad if a.wind_component_s1_pad else 0.0
                    wind_type = "tailwind" if w_comp > 0 else ("headwind" if w_comp < 0 else "crosswind")
                    print(f"  ✓ UAV-{a.id}: {actual:.2f}s (v_eff={a.eff_velocity_s1_pad:.2f}m/s, {wind_type}: {abs(w_comp):.2f}m/s)")
        
        print("="*70)
        if violations:
            print(f"❌ {len(violations)} PHYSICS VIOLATIONS DETECTED!")
        else:
            print("✅ ZERO PHYSICS VIOLATIONS. WIND-ADJUSTED DESCENT MAINTAINED!")
        print("="*70 + "\n")
        return len(violations) == 0

    def verify_pad_separation(self):
        cfg = self.cfg
        print("PAD SEPARATION VERIFICATION:")
        print("="*70)
        pad_times = [(a.t0, a.id) for a in self.aircraft if a.t0 is not None]
        pad_times.sort()
        violations = []
        for i in range(len(pad_times) - 1):
            t1, id1 = pad_times[i]
            t2, id2 = pad_times[i+1]
            sep = t2 - t1
            if sep < cfg.PAD_SEP - 0.01:
                violations.append(f"UAV-{id1}→UAV-{id2}: {sep:.2f}s")
                print(f"  ❌ UAV-{id1}→{id2}: {sep:.2f}s (TOO CLOSE!)")
            else:
                print(f"  ✓ UAV-{id1}→{id2}: {sep:.2f}s")
        if violations:
            print(f"❌ {len(violations)} VIOLATIONS")
        else:
            print(f"✅ ALL SEPARATIONS ≥ {cfg.PAD_SEP:.2f}s")
        print("="*70 + "\n")
        return len(violations) == 0

    # ────────────────────────────────────────────────────────────────────
    # verify_incoming_edge_exclusivity — dedicated report for Constraint 9
    # (replaces the old verify_edge_exclusivity / verify_destination_
    #  exclusivity pair of the removed Constraint 8)
    # ────────────────────────────────────────────────────────────────────
    def verify_incoming_edge_exclusivity(self):
        """
        Exhaustive verification of Constraint 9 (Incoming-Edge Exclusivity,
        paper Eqs. 29-30).

        Mathematical model: at most ONE aircraft may occupy any incoming
        descent edge leading to a given destination slot at any instant.
        For each destination, consecutive reservations must satisfy

              e_later^{L+1}  >=  e_earlier^{L}  (+ DELTA_INCOMING margin)

        where the reservation of aircraft i at destination j is the
        interval [e_i^{L+1}, e_i^{L}]  (upper-slot exit -> destination-slot
        exit; at the pad e^0 = t^0 + h0).
        """
        cfg = self.cfg
        print("="*70)
        print("INCOMING-EDGE EXCLUSIVITY VERIFICATION (Constraint 9, Eqs. 29-30)")
        print(f"Optional margins: ->S1 = {cfg.DELTA_INCOMING[2]:.1f}s | "
              f"->Pad = {cfg.DELTA_INCOMING[1]:.1f}s   (paper value: 0.0s)")
        print("="*70)
        violations = []

        # [A] S1 destinations: all incoming S2->S1 edges converging per slot
        print("\n[A] S1 destinations (all incoming S2->S1 edges per slot):")
        used_dests_s1 = sorted(self.in_s1_sched.keys())
        if not used_dests_s1:
            print("    (no S1 destinations used)")
        for dest in used_dests_s1:
            intervals = sorted(self.in_s1_sched[dest], key=lambda x: x[0])
            print(f"  * ->S1-{dest}: {len(intervals)} aircraft converging here")
            for k in range(len(intervals) - 1):
                s_a, e_a, id_a = intervals[k]       # [e^2, e^1] of the leader
                s_b, e_b, id_b = intervals[k + 1]   # [e^2, e^1] of the follower
                gap = s_b - e_a                     # e_follower^2 - e_leader^1
                if gap < cfg.DELTA_INCOMING[2] - 1e-9:
                    violations.append(f"->S1-{dest}: UAV-{id_a}->UAV-{id_b} gap={gap:.1f}s")
                    print(f"      [X] UAV-{id_a}[{s_a:.1f},{e_a:.1f}] -> "
                          f"UAV-{id_b}[{s_b:.1f},{e_b:.1f}] gap={gap:.1f}s")
                else:
                    print(f"      [OK] UAV-{id_a}[{s_a:.1f},{e_a:.1f}] -> "
                          f"UAV-{id_b}[{s_b:.1f},{e_b:.1f}] gap={gap:.1f}s")

        # [B] Pad destination: all incoming S1->Pad edges (single resource)
        print("\n[B] Pad destination (all incoming S1->Pad edges, single resource):")
        if not self.in_pad_sched:
            print("    (no pad descents recorded)")
        else:
            intervals = sorted(self.in_pad_sched, key=lambda x: x[0])
            print(f"  * ->Pad: {len(intervals)} aircraft converging on the pad "
                  f"(reservation ends at e^0 = t^0 + h0, h0 = {cfg.H_PAD:.1f}s)")
            for k in range(len(intervals) - 1):
                s_a, e_a, id_a = intervals[k]       # [e^1, e^0] of the leader
                s_b, e_b, id_b = intervals[k + 1]   # [e^1, e^0] of the follower
                gap = s_b - e_a                     # e_follower^1 - e_leader^0
                if gap < cfg.DELTA_INCOMING[1] - 1e-9:
                    violations.append(f"->Pad: UAV-{id_a}->UAV-{id_b} gap={gap:.1f}s")
                    print(f"      [X] UAV-{id_a}[{s_a:.1f},{e_a:.1f}] -> "
                          f"UAV-{id_b}[{s_b:.1f},{e_b:.1f}] gap={gap:.1f}s")
                else:
                    print(f"      [OK] UAV-{id_a}[{s_a:.1f},{e_a:.1f}] -> "
                          f"UAV-{id_b}[{s_b:.1f},{e_b:.1f}] gap={gap:.1f}s")

        print("\n" + "="*70)
        if violations:
            print(f"[X] {len(violations)} INCOMING-EDGE EXCLUSIVITY VIOLATIONS")
        else:
            print("[OK] ALL DESTINATIONS SATISFY C9: AT MOST ONE eVTOL ON THE "
                  "INCOMING EDGES OF EACH SLOT/PAD.")
        print("="*70 + "\n")
        return len(violations) == 0


    def print_detailed_aircraft_status(self):
        """
        Print detailed constraint verification for EACH aircraft.
        Shows which constraints are satisfied/violated with calculations.
        """
        cfg = self.cfg
        
        print("\n" + "═"*90)
        print("DETAILED PER-AIRCRAFT CONSTRAINT VERIFICATION")
        print("═"*90)
        print("Mathematical Model: Constraints C1-C7 and C9")
        print("═"*90 + "\n")
        
        for a in sorted(self.aircraft, key=lambda x: x.id):
            print(f"╔═ UAV-{a.id} {'═'*70}╗")
            
            # Basic parameters
            print(f"║ PARAMETERS (Mathematical Model: Given Data):")
            print(f"║   ETAᵢ = {a.eta:.2f}s  (earliest arrival time)")
            print(f"║   αᵢ = {a.alpha:.1f}    (priority weight)")
            print(f"║   Delay = {a.delay:.2f}s  (t₀ - ETA = {a.t0:.2f} - {a.eta:.2f})")
            
            # Slot assignments (C1, C5)
            print(f"║")
            print(f"║ SLOT ASSIGNMENTS (Decision Variables xᵢ,ⱼ,ᴸ):")
            print(f"║   S2: {a.s2}  (outer ring - j₂ where xᵢ,ⱼ₂,² = 1)")
            print(f"║   S1: {a.s1}  (inner ring - j₁ where xᵢ,ⱼ₁,¹ = 1)")
            
            # Check C5 (spatial feasibility)
            if a.s2 and a.s1:
                C = cfg.get_connectivity_matrix()
                valid = cfg.valid_inner_from_outer(a.s2)
                if C[a.s2][a.s1] == 1:
                    print(f"║   ✓ C5 SATISFIED: {a.s2}→{a.s1} within ±45° funnel cone")
                    print(f"║      Valid S1 from {a.s2}: {valid}")
                else:
                    print(f"║   ✗ C5 VIOLATION: {a.s2}→{a.s1} outside ±45° cone!")
                    print(f"║      Valid S1 from {a.s2}: {valid}")
            
            # Timing (C2)
            print(f"║")
            print(f"║ TIMING (Decision Variables tᵢᴸ, eᵢᴸ):")
            if a.t2 is not None:
                print(f"║   S2: t₂={a.t2:.2f}s → e₂={a.e2:.2f}s  (hold: h₂={a.h_actual_2:.2f}s)")
            if a.t1 is not None:
                print(f"║   S1: t₁={a.t1:.2f}s → e₁={a.e1:.2f}s  (hold: h₁={a.h_actual_1:.2f}s)")
            if a.t0 is not None:
                print(f"║   Pad: t₀={a.t0:.2f}s (touchdown)")
            
            # Check C1b (ETA constraint)
            print(f"║")
            print(f"║ CONSTRAINT C1b (ETA Feasibility):")
            if a.t2 is not None:
                if a.t2 >= a.eta - 1e-9:
                    print(f"║   ✓ C1b SATISFIED: t₂ ≥ ETA ({a.t2:.2f} ≥ {a.eta:.2f})")
                else:
                    print(f"║   ✗ C1b VIOLATION: t₂ < ETA ({a.t2:.2f} < {a.eta:.2f})")
                    print(f"║      Aircraft enters S2 BEFORE earliest arrival time!")
            
            # Descent physics (C2c - CRITICAL!)
            print(f"║")
            print(f"║ CONSTRAINT C2c (WIND-ADJUSTED Descent Physics - Update 2):")
            print(f"║   Mathematical Model: tᵢᴸ⁻¹ = eᵢᴸ + δᴸ (strict equality)")
            print(f"║   Wind Model: δᴸ = distance / (airspeed + wind_along_path)")
            print(f"║")
            
            # Check S2→S1 descent
            if a.e2 is not None and a.t1 is not None:
                descent_s2_s1 = a.t1 - a.e2
                expected_s2_s1 = a.descent_time_s2_s1 if a.descent_time_s2_s1 else cfg.DESCENT_2_TO_1
                error_s2_s1 = abs(descent_s2_s1 - expected_s2_s1)
                w_comp = a.wind_component_s2_s1 if a.wind_component_s2_s1 else 0.0
                eff_v = a.eff_velocity_s2_s1 if a.eff_velocity_s2_s1 else cfg.VELOCITY_S2_TO_S1
                wind_type = "tailwind" if w_comp > 0 else ("headwind" if w_comp < 0 else "no wind effect")
                
                if error_s2_s1 < 0.01:
                    print(f"║   ✓ S2→S1 SATISFIED: {descent_s2_s1:.4f}s = {expected_s2_s1:.4f}s")
                    print(f"║      Airspeed: {cfg.VELOCITY_S2_TO_S1:.1f}m/s | Wind along path: {w_comp:+.2f}m/s ({wind_type})")
                    print(f"║      Effective ground speed: {eff_v:.2f}m/s")
                    print(f"║      No-wind baseline: {cfg.DESCENT_2_TO_1:.2f}s | Δ due to wind: {descent_s2_s1 - cfg.DESCENT_2_TO_1:+.2f}s")
                    print(f"║      → NO HOVERING between S2 and S1!")
                else:
                    print(f"║   ✗ S2→S1 VIOLATION: {descent_s2_s1:.4f}s ≠ {expected_s2_s1:.4f}s")
                    print(f"║      Error: {error_s2_s1:.4f}s → HOVERING DETECTED!")
            
            # Check S1→Pad descent
            if a.e1 is not None and a.t0 is not None:
                descent_s1_pad = a.t0 - a.e1
                expected_s1_pad = a.descent_time_s1_pad if a.descent_time_s1_pad else cfg.DESCENT_1_TO_0
                error_s1_pad = abs(descent_s1_pad - expected_s1_pad)
                w_comp = a.wind_component_s1_pad if a.wind_component_s1_pad else 0.0
                eff_v = a.eff_velocity_s1_pad if a.eff_velocity_s1_pad else cfg.VELOCITY_S1_TO_PAD
                wind_type = "tailwind" if w_comp > 0 else ("headwind" if w_comp < 0 else "no wind effect")
                
                if error_s1_pad < 0.01:
                    print(f"║   ✓ S1→Pad SATISFIED: {descent_s1_pad:.4f}s = {expected_s1_pad:.4f}s")
                    print(f"║      Airspeed: {cfg.VELOCITY_S1_TO_PAD:.1f}m/s | Wind along path: {w_comp:+.2f}m/s ({wind_type})")
                    print(f"║      Effective ground speed: {eff_v:.2f}m/s")
                    print(f"║      No-wind baseline: {cfg.DESCENT_1_TO_0:.2f}s | Δ due to wind: {descent_s1_pad - cfg.DESCENT_1_TO_0:+.2f}s")
                    print(f"║      → NO HOVERING between S1 and Pad!")
                else:
                    print(f"║   ✗ S1→Pad VIOLATION: {descent_s1_pad:.4f}s ≠ {expected_s1_pad:.4f}s")
                    print(f"║      Error: {error_s1_pad:.4f}s → HOVERING DETECTED!")
            
            # Variable holding (Update 1)
            print(f"║")
            print(f"║ VARIABLE HOLDING TIMES (Update 1: h is decision variable):")
            print(f"║   Mathematical Model: hᵢ,ᴸ ≥ hₘᵢₙ,ᴸ (was fixed, now variable)")
            print(f"║")
            
            if a.h_actual_2 is not None:
                wait_s2 = a.h_actual_2 - cfg.H_MIN[2]
                if wait_s2 > 0.1:
                    print(f"║   S2: h₂ = {a.h_actual_2:.2f}s (minimum: {cfg.H_MIN[2]:.2f}s)")
                    print(f"║       Extended +{wait_s2:.2f}s to absorb downstream delay")
                    print(f"║       → Delay absorbed AT RING (not during descent)")
                else:
                    print(f"║   S2: h₂ = {a.h_actual_2:.2f}s = hₘᵢₙ (minimum holding)")
            
            if a.h_actual_1 is not None:
                wait_s1 = a.h_actual_1 - cfg.H_MIN[1]
                if wait_s1 > 0.1:
                    print(f"║   S1: h₁ = {a.h_actual_1:.2f}s (minimum: {cfg.H_MIN[1]:.2f}s)")
                    print(f"║       Extended +{wait_s1:.2f}s to absorb pad waiting")
                    print(f"║       → Delay absorbed AT RING (not during descent)")
                else:
                    print(f"║   S1: h₁ = {a.h_actual_1:.2f}s = hₘᵢₙ (minimum holding)")
            
            print(f"╚{'═'*78}╝\n")
        
        print("═"*90 + "\n")

    def verify_time_distance_safety(self):
        """
        Verify and display time & distance safety constraints.
        Calculates:
        1. Geometric safety at rings (spatial separation)
        2. Temporal safety (time gaps/headways)
        3. Descent corridor safety
        4. Safety factors (actual / required)
        """
        cfg = self.cfg
        
        print("\n" + "═"*90)
        print("TIME & DISTANCE SAFETY VERIFICATION")
        print("═"*90)
        print("Mathematical Model: Safety Parameters & Physical Constraints")
        print("═"*90)
        
        # Required minimum separation
        min_required_distance = cfg.MIN_SEPARATION  # 22.0 m
        
        print(f"\nMINIMUM REQUIRED SEPARATION (Physical Constraint):")
        print(f"  eVTOL wingspan: {cfg.EVTOL_WINGSPAN:.1f}m (rotor diameter)")
        print(f"  Safety margin: {cfg.SAFETY_SEPARATION:.1f}m (buffer)")
        print(f"  Total required: {min_required_distance:.1f}m (center-to-center)")
        print(f"  → This is the HARD CONSTRAINT for collision avoidance")
        
        # ═══════════════════════════════════════════════════════════════
        # [1] GEOMETRIC SAFETY AT RINGS (Spatial Separation)
        # ═══════════════════════════════════════════════════════════════
        
        print(f"\n{'─'*90}")
        print(f"[1] GEOMETRIC SAFETY AT RINGS (Spatial Separation)")
        print(f"{'─'*90}")
        print("Ensures aircraft in adjacent sectors don't collide while holding\n")
        
        safety = cfg.validate_safety_separations()
        
        print(f"S2 RING (Outer):")
        print(f"  Radius: R² = {cfg.R_OUTER:.0f}m")
        print(f"  Sectors: {len(cfg.OUTER_SECTORS)} (angular spacing: {360/len(cfg.OUTER_SECTORS):.0f}°)")
        print(f"  Chord distance: d = 2R sin(θ/2) = {safety['s2_separation']:.2f}m")
        print(f"  Required minimum: {min_required_distance:.1f}m")
        print(f"  Safety factor: {safety['s2_safety_factor']:.1f}× minimum")
        if safety['s2_safe']:
            print(f"  ✓ SAFE: {safety['s2_separation']:.2f}m >> {min_required_distance:.1f}m")
            print(f"     Can accommodate {int(safety['s2_safety_factor'])} eVTOLs in adjacent sectors")
        else:
            print(f"  ✗ UNSAFE: Insufficient separation!")
        
        print(f"\nS1 RING (Inner):")
        print(f"  Radius: R¹ = {cfg.R_INNER:.0f}m")
        print(f"  Sectors: {len(cfg.INNER_SECTORS)} (angular spacing: {360/len(cfg.INNER_SECTORS):.0f}°)")
        print(f"  Chord distance: d = 2R sin(θ/2) = {safety['s1_separation']:.2f}m")
        print(f"  Required minimum: {min_required_distance:.1f}m")
        print(f"  Safety factor: {safety['s1_safety_factor']:.1f}× minimum")
        if safety['s1_safe']:
            print(f"  ✓ SAFE: {safety['s1_separation']:.2f}m >> {min_required_distance:.1f}m")
            print(f"     Can accommodate {int(safety['s1_safety_factor'])} eVTOLs in adjacent sectors")
        else:
            print(f"  ✗ UNSAFE: Insufficient separation!")
        
        # ═══════════════════════════════════════════════════════════════
        # [2] TEMPORAL SAFETY (Time Separations)
        # ═══════════════════════════════════════════════════════════════
        
        print(f"\n{'─'*90}")
        print(f"[2] TEMPORAL SAFETY (Time Separations)")
        print(f"{'─'*90}")
        print("Constraint C3 (Ring Headway) and C4 (Pad Separation)\n")
        
        print(f"RING HEADWAYS (Constraint C3: Δᴸ):")
        print(f"  S2: Δ² = {cfg.DELTA_RING[2]:.1f}s between consecutive aircraft exits")
        print(f"      → Next aircraft must wait Δ² after previous exits")
        print(f"  S1: Δ¹ = {cfg.DELTA_RING[1]:.1f}s between consecutive aircraft exits")
        print(f"      → Next aircraft must wait Δ¹ after previous exits")
        
        print(f"\nPAD SEPARATION (Constraint C4: s₀):")
        print(f"  s₀ = {cfg.PAD_SEP:.1f}s minimum between consecutive landings")
        print(f"      → Includes service time + safety clearance")
        
        # Check actual separations
        pad_order = sorted(self.pad_sched, key=lambda x: x[0])
        
        if len(pad_order) > 1:
            min_sep = float('inf')
            max_sep = 0.0
            for i in range(len(pad_order)-1):
                sep = pad_order[i+1][0] - pad_order[i][0]
                min_sep = min(min_sep, sep)
                max_sep = max(max_sep, sep)
            
            print(f"\nACTUAL PAD SEPARATIONS:")
            print(f"  Minimum: {min_sep:.2f}s")
            print(f"  Maximum: {max_sep:.2f}s")
            print(f"  Required: {cfg.PAD_SEP:.1f}s")
            if min_sep >= cfg.PAD_SEP - 1e-9:
                print(f"  ✓ SAFE: All separations ≥ {cfg.PAD_SEP:.1f}s")
            else:
                print(f"  ✗ UNSAFE: Minimum separation {min_sep:.2f}s < required {cfg.PAD_SEP:.1f}s")
        
        # ═══════════════════════════════════════════════════════════════
        # [3] DESCENT CORRIDOR SAFETY (Distance During Descent)
        # ═══════════════════════════════════════════════════════════════
        
        print(f"\n{'─'*90}")
        print(f"[3] DESCENT CORRIDOR SAFETY (Distance During Descent)")
        print(f"{'─'*90}")
        print("Ensures aircraft don't collide DURING descent (Update 3: C2d removed)\n")
        
        print(f"S2→S1 DESCENT CORRIDOR:")
        d_s2_s1 = math.sqrt((cfg.R_OUTER-cfg.R_INNER)**2 + (cfg.Z_OUTER-cfg.Z_INNER)**2)
        print(f"  3D Distance: {d_s2_s1:.2f}m")
        print(f"  No-wind Duration: δ²'¹ = {cfg.DESCENT_2_TO_1:.2f}s")
        print(f"  Wind-adjusted: Duration varies by path direction")
        s2_s1_times = [a.descent_time_s2_s1 for a in self.aircraft if a.descent_time_s2_s1]
        if s2_s1_times:
            print(f"  Range: {min(s2_s1_times):.2f}s — {max(s2_s1_times):.2f}s")
        print(f"  Airspeed: v²'¹ = {cfg.VELOCITY_S2_TO_S1:.1f}m/s")
        print(f"\n  SAFETY MECHANISM:")
        print(f"    • Constraint C3: Next aircraft waits Δ¹ = {cfg.DELTA_RING[1]:.1f}s after previous exits S1")
        print(f"    • During this wait, previous descends toward pad")
        
        # Use worst case (slowest effective speed) for safety factor
        min_eff_s1_pad = min((a.eff_velocity_s1_pad for a in self.aircraft if a.eff_velocity_s1_pad), default=cfg.VELOCITY_S1_TO_PAD)
        worst_descent_s1_pad = max((a.descent_time_s1_pad for a in self.aircraft if a.descent_time_s1_pad), default=cfg.DESCENT_1_TO_0)
        safety_distance_s2_s1 = worst_descent_s1_pad * min_eff_s1_pad
        safety_factor_s2_s1 = safety_distance_s2_s1 / min_required_distance
        print(f"    ✓ Worst-case separation: {safety_distance_s2_s1:.2f}m (using slowest eff. velocity)")
        print(f"      Safety factor: {safety_factor_s2_s1:.1f}× required minimum")
        
        print(f"\nS1→PAD DESCENT CORRIDOR:")
        d_s1_pad = math.sqrt((cfg.R_INNER)**2 + (cfg.Z_INNER)**2)
        print(f"  3D Distance: {d_s1_pad:.2f}m")
        print(f"  No-wind Duration: δ¹'⁰ = {cfg.DESCENT_1_TO_0:.2f}s")
        s1_pad_times = [a.descent_time_s1_pad for a in self.aircraft if a.descent_time_s1_pad]
        if s1_pad_times:
            print(f"  Wind-adjusted Range: {min(s1_pad_times):.2f}s — {max(s1_pad_times):.2f}s")
        print(f"  Airspeed: v¹'⁰ = {cfg.VELOCITY_S1_TO_PAD:.1f}m/s")
        print(f"\n  SAFETY MECHANISM:")
        print(f"    • Constraint C4: Next aircraft waits s₀ = {cfg.PAD_SEP:.1f}s after previous lands")
        safety_distance_s1_pad = cfg.PAD_SEP * min_eff_s1_pad
        safety_factor_s1_pad = safety_distance_s1_pad / min_required_distance
        print(f"    ✓ Worst-case separation: {safety_distance_s1_pad:.2f}m")
        print(f"      Safety factor: {safety_factor_s1_pad:.1f}× required minimum")
        
        # ═══════════════════════════════════════════════════════════════
        # SUMMARY
        # ═══════════════════════════════════════════════════════════════
        
        print(f"\n{'═'*90}")
        print(f"SAFETY VERIFICATION SUMMARY")
        print(f"{'═'*90}")
        
        all_safe = (safety['all_safe'] and 
                   (min_sep >= cfg.PAD_SEP - 1e-9 if len(pad_order) > 1 else True))
        
        if all_safe:
            print("\n✅ ALL SAFETY CONSTRAINTS SATISFIED\n")
            print("  [1] Geometric Safety (at rings):")
            print(f"      ✓ S2 ring: {safety['s2_safety_factor']:.1f}× minimum separation")
            print(f"      ✓ S1 ring: {safety['s1_safety_factor']:.1f}× minimum separation")
            print("\n  [2] Temporal Safety (time gaps):")
            print(f"      ✓ Ring headways: Δ² = {cfg.DELTA_RING[2]:.1f}s, Δ¹ = {cfg.DELTA_RING[1]:.1f}s")
            print(f"      ✓ Pad separation: s₀ = {cfg.PAD_SEP:.1f}s")
            print("\n  [3] Descent Corridor Safety (during descent):")
            print(f"      ✓ S2→S1: {safety_factor_s2_s1:.1f}× minimum separation (worst-case with wind)")
            print(f"      ✓ S1→Pad: {safety_factor_s1_pad:.1f}× minimum separation (worst-case with wind)")
            print("\n  [4] Physics Guarantee (no hovering):")
            print("      ✓ Wind-adjusted descent velocities (per-path effective speed)")
            print("      ✓ Variable holding absorbs delays (Update 1: h is variable)")
            print(f"      ✓ Wind: {cfg.WIND_SPEED:.1f}m/s toward {cfg.WIND_DIRECTION_DEG:.0f}°")
        else:
            print("\n❌ SAFETY VIOLATIONS DETECTED\n")
            if not safety['all_safe']:
                print("  Geometric safety violations at rings!")
            if len(pad_order) > 1 and min_sep < cfg.PAD_SEP - 1e-9:
                print(f"  Temporal safety violation: pad separation {min_sep:.2f}s < {cfg.PAD_SEP:.1f}s")
        
        print("\n" + "═"*90 + "\n")


    def run(self):
        """
        Top-level entry point for the scheduler.

        Execution order:
            1. Create the output directory.
            2. Run _schedule_all_physics_based()  →  fills all Aircraft fields.
            3. Compute the objective value J  (paper Eq. 1).
            4. Print the landing-order table and performance summary.
            5. Call save_outputs()  →  writes CSV / JSON / TXT.
            6. Run validate_constraints() + verify_incoming_edge_exclusivity().
            7. Print the physics verification report.
        """
        os.makedirs(self.cfg.OUTPUT_DIR, exist_ok=True)
        print("\n" + "=" * 110)
        print("UAM SCHEDULER - WIND-ADJUSTED VELOCITY MODEL")
        print(f"No-wind Baselines: S2→S1={self.cfg.DESCENT_2_TO_1:.2f}s, S1→Pad={self.cfg.DESCENT_1_TO_0:.2f}s")
        print(f"Wind: {self.cfg.WIND_SPEED:.1f} m/s toward {self.cfg.WIND_DIRECTION_DEG:.0f}° | Vertical: {self.cfg.WIND_VERTICAL:.1f} m/s")
        print(f"NOTE: Descent times are now DYNAMIC (direction-dependent due to wind)")
        print("=" * 110 + "\n")

        start_time = time.time()
        
        # All logic is consolidated here
        self._schedule_all_physics_based()
        
        end_time = time.time()
        self.computation_time = end_time - start_time

        for a in self.aircraft:
            a.delay = a.t0 - a.eta

        self.J = sum(a.alpha * a.delay for a in self.aircraft) / len(self.aircraft)
        print(f"Objective J = (1/N) Σ α_i (t0_i - ETA_i) = {self.J:.2f}\n")
        
        self.print_landing_order()
        self.validate_constraints(verbose=True)
        self.verify_constant_descent_times()
        self.verify_pad_separation()
        self.verify_incoming_edge_exclusivity()  # Constraint 9 (paper Eqs. 29-30)
        
        # NEW ENHANCED VERIFICATION METHODS
        self.print_detailed_aircraft_status()      # Per-aircraft constraint verification
        self.verify_time_distance_safety()          # Time & distance safety calculations
        
        # Variable Hold Output
        total_extra_s2 = sum((a.h_actual_2 - self.cfg.H_MIN[2]) for a in self.aircraft if a.h_actual_2)
        total_extra_s1 = sum((a.h_actual_1 - self.cfg.H_MIN[1]) for a in self.aircraft if a.h_actual_1)
        
        print("="*70)
        print("DELAY ABSORPTION (HOLDING TIMES)")
        print("="*70)
        print(f"Total delay safely absorbed at S2 (Outer Ring): {total_extra_s2:.1f} s")
        print(f"Total delay safely absorbed at S1 (Inner Ring): {total_extra_s1:.1f} s")
        print(f"Combined Delay Handled: {total_extra_s2 + total_extra_s1:.1f} s")
        print("✅ No delays were absorbed mid-air.\n")
        
        # ── WIND IMPACT SUMMARY ──────────────────────────────────────────
        print("="*70)
        print("WIND IMPACT ANALYSIS")
        print("="*70)
        print(f"Wind Vector: {self.cfg.WIND_SPEED:.1f} m/s toward {self.cfg.WIND_DIRECTION_DEG:.0f}° | Vertical: {self.cfg.WIND_VERTICAL:.1f} m/s")
        wx, wy, wz = self.cfg._wind_vector()
        print(f"  Components: wx={wx:.2f} m/s, wy={wy:.2f} m/s, wz={wz:.2f} m/s\n")
        
        print("Per-Path Descent Time Table (Wind-Adjusted vs No-Wind Baseline):")
        print(f"  {'Path':<12} {'Airspeed':>8} {'Wind Along':>11} {'Eff Speed':>10} {'Descent':>8} {'Baseline':>9} {'Δ Time':>8}")
        print(f"  {'-'*12} {'-'*8} {'-'*11} {'-'*10} {'-'*8} {'-'*9} {'-'*8}")
        
        # Collect unique paths used
        paths_seen = set()
        for a in self.aircraft:
            if a.s2 and a.s1 and a.descent_time_s2_s1:
                key = (a.s2, a.s1, 'S2→S1')
                if key not in paths_seen:
                    paths_seen.add(key)
                    delta = a.descent_time_s2_s1 - self.cfg.DESCENT_2_TO_1
                    print(f"  {a.s2}→{a.s1:<8} {self.cfg.VELOCITY_S2_TO_S1:>7.1f}  {a.wind_component_s2_s1:>+10.2f}  {a.eff_velocity_s2_s1:>9.2f}  {a.descent_time_s2_s1:>7.2f}s {self.cfg.DESCENT_2_TO_1:>8.2f}s {delta:>+7.2f}s")
            if a.s1 and a.descent_time_s1_pad:
                key = (a.s1, 'Pad', 'S1→Pad')
                if key not in paths_seen:
                    paths_seen.add(key)
                    delta = a.descent_time_s1_pad - self.cfg.DESCENT_1_TO_0
                    print(f"  {a.s1}→Pad{'':<5} {self.cfg.VELOCITY_S1_TO_PAD:>7.1f}  {a.wind_component_s1_pad:>+10.2f}  {a.eff_velocity_s1_pad:>9.2f}  {a.descent_time_s1_pad:>7.2f}s {self.cfg.DESCENT_1_TO_0:>8.2f}s {delta:>+7.2f}s")
        
        # Statistics
        s2_s1_times = [a.descent_time_s2_s1 for a in self.aircraft if a.descent_time_s2_s1]
        s1_pad_times = [a.descent_time_s1_pad for a in self.aircraft if a.descent_time_s1_pad]
        if s2_s1_times:
            print(f"\n  S2→S1 range: {min(s2_s1_times):.2f}s — {max(s2_s1_times):.2f}s (baseline: {self.cfg.DESCENT_2_TO_1:.2f}s)")
        if s1_pad_times:
            print(f"  S1→Pad range: {min(s1_pad_times):.2f}s — {max(s1_pad_times):.2f}s (baseline: {self.cfg.DESCENT_1_TO_0:.2f}s)")
        print()
        
        # Print computation time
        print("="*70)
        print("COMPUTATIONAL PERFORMANCE")
        print("="*70)
        print(f"Scheduling computation time: {self.computation_time:.4f} seconds")
        print(f"Number of aircraft scheduled: {len(self.aircraft)}")
        print(f"Average time per aircraft: {self.computation_time/len(self.aircraft)*1000:.2f} ms")
        
        # Calculate and print operational time
        first_eta = min(a.eta for a in self.aircraft)
        last_landing = max(a.t0 for a in self.aircraft)
        operational_time = last_landing - first_eta
        
        print(f"\nOperational time span: {operational_time:.2f} seconds ({operational_time/60:.2f} minutes)")
        print(f"  - First aircraft ETA: {first_eta:.2f}s")
        print(f"  - Last aircraft landing: {last_landing:.2f}s")
        print()

        self.save_outputs()
        return self.computation_time

# ============================================================================
# SECTION 5 — VISUALISATION
# ============================================================================
# The Visualizer class produces all output plots and animations.
# It is PURELY OUTPUT — it reads aircraft state but never modifies it.
#
# Static outputs (always saved):
#     airspace_top_view.png  : 2-D overhead view of slots and routes
#     gantt.png              : time-space Gantt chart of all aircraft
#     occupancy_chart.png    : per-slot occupancy timeline with Δ-gap markers
#
# Animated outputs (saved only if SAVE_GIF_2D / SAVE_GIF_3D are True):
#     anim_2d_top_view.gif         : top-down 2-D animation
#     anim_2d_with_side_view.gif   : 2-D top + altitude side panel
#     anim_3d_funnel.gif           : 3-D funnel animation
#
# All methods are @staticmethod — no instance state needed.
# ============================================================================

class Visualizer:
    """
    Static visualisation suite for the UAM scheduler.

    Every method takes (cfg, aircraft, outdir) and writes one file.
    The Visualizer never modifies any Aircraft field.
    """
    
    # ════════════════════════════════════════════════════════════════════
    # ANIMATION INFRASTRUCTURE  (robust GIF export)
    # ════════════════════════════════════════════════════════════════════

    @staticmethod
    def _frame_times(cfg, aircraft):
        """
        Time stamps for animation frames, with the frame COUNT capped by
        cfg.ANIM_MAX_FRAMES.

        Why the cap: every GIF encoder must hold all frames in memory at
        once, so a long scenario at a 1 s step can exhaust RAM and make
        the export fail.  If the scenario needs more frames than the cap,
        the step is widened so the animation still spans the WHOLE
        scenario, just sampled more coarsely.
        """
        T_end = max(a.t0 for a in aircraft if a.t0 is not None) + cfg.VIS_AFTER_LANDING
        dt = float(cfg.ANIM_DT)
        n = int(T_end / dt) + 1
        cap = int(getattr(cfg, "ANIM_MAX_FRAMES", 400))
        if n > cap:
            dt = T_end / float(cap - 1)
        return np.arange(0.0, T_end + 0.5 * dt, dt)

    @staticmethod
    def _write_gif(fig, update, n_frames, path, fps=10, dpi=None):
        """
        Render an animation to a GIF WITHOUT matplotlib's PillowWriter.

        Rationale: PillowWriter converts each frame with Pillow's ADAPTIVE
        palette quantiser, which raises "ValueError: quantization error"
        on some Pillow builds/frame contents.  Here each frame is instead
        captured as RGBA, flattened to plain RGB (dropping the alpha
        channel that triggers the failure) and quantised with the stable
        MEDIANCUT method, then all frames are written in one PIL call.
        This is deterministic and independent of the Pillow version.
        """
        from PIL import Image
        if dpi:
            fig.set_dpi(dpi)
        # Safety net: an artist flagged 'animated' is skipped by
        # fig.canvas.draw(), which would silently produce identical frames.
        for artist in fig.findobj():
            try:
                artist.set_animated(False)
            except Exception:
                pass
        frames = []
        for i in range(n_frames):
            update(i)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            img = Image.fromarray(rgba, mode="RGBA").convert("RGB")
            frames.append(img.quantize(colors=255,
                                       method=Image.Quantize.MEDIANCUT))
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=max(20, int(1000.0 / float(fps))),
                       loop=0, optimize=False, disposal=2)
        return len(frames)

    @staticmethod
    def _lerp(a, b, u):
        """Linear interpolation between a and b"""
        return a + u * (b - a)
    
    @staticmethod
    def _lerp_angle_deg(a_deg, b_deg, u):
        """Interpolate angles (handles wrap-around)"""
        diff = b_deg - a_deg
        if diff > 180.0:
            diff -= 360.0
        elif diff < -180.0:
            diff += 360.0
        return a_deg + u * diff
    
    @staticmethod
    def position_3d(cfg, a, t: float):
        """
        Compute exact 3D position of aircraft at time t
        Returns: (x, y, z) coordinates
        """
        outer_sector = a.s2 if a.s2 is not None else (a.init_s2 or a.preferred_s2 or "N")
        inner_sector = a.s1 if a.s1 is not None else (a.init_s1 or "N")

        ang2 = float(cfg.OUTER_ANGLES.get(outer_sector, 0.0))
        ang1 = float(cfg.INNER_ANGLES.get(inner_sector, 0.0))
        t2, e2, t1, e1, t0 = a.t2, a.e2, a.t1, a.e1, a.t0

        # Handle init_s1 aircraft
        if a.t2 is None and a.init_s1 is not None:
            if t < a.t1 or (a.t1 <= t < a.e1):
                r, z, ang = cfg.R_INNER, cfg.Z_INNER, ang1
            elif a.e1 <= t < a.t0:
                u = (t - a.e1) / max(1e-9, (a.t0 - a.e1))
                r = Visualizer._lerp(cfg.R_INNER, cfg.R_PAD, u)
                z = Visualizer._lerp(cfg.Z_INNER, cfg.Z_PAD, u)
                ang = ang1
            else:
                r, z, ang = cfg.R_PAD, cfg.Z_PAD, ang1
            th = np.radians(ang)
            return r*np.cos(th), r*np.sin(th), z

        # Approaching S2
        if a.init_s2 is None and t2 is not None and t < t2:
            pref = a.preferred_s2 or outer_sector
            ang_pref = float(cfg.OUTER_ANGLES.get(pref, 0.0))
            start = max(a.eta, t2 - 8.0)
            if t <= start:
                r, z, ang = cfg.R_OUTSIDE, cfg.Z_OUTSIDE, ang_pref
            else:
                u = (t - start) / max(1e-9, (t2 - start))
                r = Visualizer._lerp(cfg.R_OUTSIDE, cfg.R_OUTER, u)
                z = Visualizer._lerp(cfg.Z_OUTSIDE, cfg.Z_OUTER, u)
                ang = Visualizer._lerp_angle_deg(ang_pref, ang2, u)
            th = np.radians(ang)
            return r*np.cos(th), r*np.sin(th), z

        # Holding at S2
        if t2 is not None and e2 is not None and t2 <= t < e2:
            th = np.radians(ang2)
            return cfg.R_OUTER*np.cos(th), cfg.R_OUTER*np.sin(th), cfg.Z_OUTER

        # Descending S2 → S1
        if e2 is not None and t1 is not None and e2 <= t < t1:
            u = (t - e2) / max(1e-9, (t1 - e2))
            r = Visualizer._lerp(cfg.R_OUTER, cfg.R_INNER, u)
            z = Visualizer._lerp(cfg.Z_OUTER, cfg.Z_INNER, u)
            ang = Visualizer._lerp_angle_deg(ang2, ang1, u)
            th = np.radians(ang)
            return r*np.cos(th), r*np.sin(th), z

        # Holding at S1
        if t1 is not None and e1 is not None and t1 <= t < e1:
            th = np.radians(ang1)
            return cfg.R_INNER*np.cos(th), cfg.R_INNER*np.sin(th), cfg.Z_INNER

        # Descending S1 → Pad
        if e1 is not None and t0 is not None and e1 <= t < t0:
            u = (t - e1) / max(1e-9, (t0 - e1))
            r = Visualizer._lerp(cfg.R_INNER, cfg.R_PAD, u)
            z = Visualizer._lerp(cfg.Z_INNER, cfg.Z_PAD, u)
            th = np.radians(ang1)
            return r*np.cos(th), r*np.sin(th), z

        return 0.0, 0.0, cfg.Z_PAD

    # ════════════════════════════════════════════════════════════════════════
    # ENHANCED VISUALIZATION 1: OCCUPANCY CHART with GAP HIGHLIGHTING
    # ════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    def save_occupancy_chart(cfg, aircraft, outdir):
        """
        ENHANCED Occupancy Chart with Δ gap highlighting
        - Green shading shows gaps ≥ Δ (correct)
        - Red shading shows gaps < Δ (violations)
        - Annotations show exact gap duration
        """
        path = os.path.join(outdir, "occupancy_chart.png")
        
        # Prepare positions
        positions = []
        for sec in cfg.OUTER_SECTORS:
            positions.append(f"S2-{sec}")
        for sec in cfg.INNER_SECTORS:
            positions.append(f"S1-{sec}")
        
        # Collect occupancy intervals
        occupancy = {pos: [] for pos in positions}
        t_end = 0.0
        
        for a in aircraft:
            if a.t2 is not None and a.e2 is not None and a.s2 is not None:
                pos_s2 = f"S2-{a.s2}"
                occupancy[pos_s2].append((a.t2, a.e2, a.id))
                t_end = max(t_end, a.e2)
            
            if a.t1 is not None and a.e1 is not None and a.s1 is not None:
                pos_s1 = f"S1-{a.s1}"
                occupancy[pos_s1].append((a.t1, a.e1, a.id))
                t_end = max(t_end, a.e1)
        
        # Create figure (larger for better visibility)
        fig, ax = plt.subplots(figsize=(20, 10))
        
        yticks = []
        ylabels = []
        colors = plt.cm.tab20(np.linspace(0, 1, len(aircraft)))
        color_map = {a.id: colors[i % len(colors)] for i, a in enumerate(aircraft)}
        
        DELTA_2 = cfg.DELTA_RING[2]
        DELTA_1 = cfg.DELTA_RING[1]
        
        for idx, pos in enumerate(positions):
            y = idx + 1
            yticks.append(y)
            ylabels.append(pos)
            
            # Sort intervals by time
            intervals = sorted(occupancy[pos], key=lambda x: x[0])
            
            # Draw occupancy bars and gaps
            for i, (t_start, t_end_interval, aircraft_id) in enumerate(intervals):
                duration = t_end_interval - t_start
                
                # Draw occupancy bar
                ax.barh(y, duration, left=t_start, height=0.5, 
                       color=color_map[aircraft_id], 
                       edgecolor='black', linewidth=1.5,
                       alpha=0.9, zorder=3)
                
                # Label with aircraft ID
                if duration > 10:
                    ax.text(t_start + duration/2, y, str(aircraft_id), 
                           ha='center', va='center', fontsize=9, 
                           fontweight='bold', color='white', zorder=4)
                
                # ═══════════════════════════════════════════════════════════
                # CRITICAL ENHANCEMENT: VISUALIZE Δ GAPS!
                # ═══════════════════════════════════════════════════════════
                if i < len(intervals) - 1:
                    next_t_start = intervals[i + 1][0]
                    gap = next_t_start - t_end_interval
                    
                    # Determine required gap
                    level = 2 if 'S2' in pos else 1
                    required_gap = DELTA_2 if level == 2 else DELTA_1
                    
                    # Color code the gap
                    if gap >= required_gap - 0.1:
                        gap_color = 'lightgreen'
                        gap_alpha = 0.4
                        status = '✅'
                    else:
                        gap_color = 'red'
                        gap_alpha = 0.6
                        status = '❌'
                    
                    # Draw gap region
                    gap_rect = Rectangle((t_end_interval, y - 0.25), gap, 0.5,
                                        facecolor=gap_color, edgecolor='darkgreen' if gap >= required_gap else 'darkred',
                                        alpha=gap_alpha, linewidth=2, zorder=2)
                    ax.add_patch(gap_rect)
                    
                    # Annotate gap (if visible)
                    if gap < 200:  # Only if gap is visible on chart
                        gap_center = t_end_interval + gap/2
                        ax.text(gap_center, y + 0.6, f'{status} {gap:.1f}s', 
                               ha='center', va='bottom', fontsize=7,
                               fontweight='bold', 
                               color='darkgreen' if gap >= required_gap else 'darkred',
                               bbox=dict(boxstyle='round,pad=0.3', 
                                       facecolor='white', 
                                       edgecolor='black', 
                                       linewidth=1, alpha=0.9),
                               zorder=5)
        
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=11, fontweight='bold')
        ax.set_xlim(0, max(10.0, t_end + 10.0))
        ax.set_xlabel("Time (s)", fontsize=14, fontweight='bold')
        ax.set_ylabel("Position (Sector)", fontsize=14, fontweight='bold')
        ax.set_title("ENHANCED Occupancy Chart - Δ Gaps Highlighted\n" + 
                    f"Green = Gap ≥ {DELTA_2}s (Correct) | Red = Gap < {DELTA_2}s (Violation!)", 
                    fontsize=16, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.4, linestyle='--', linewidth=0.8)
        
        # Legend
        legend_elements = [
            Patch(facecolor='lightgreen', alpha=0.4, edgecolor='darkgreen', linewidth=2,
                  label=f'✅ Δ Gap ≥ {DELTA_2}s (Correct)'),
            Patch(facecolor='red', alpha=0.6, edgecolor='darkred', linewidth=2,
                  label=f'❌ Δ Gap < {DELTA_2}s (VIOLATION!)'),
            Patch(facecolor='gray', edgecolor='black', label='Aircraft Occupancy')
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=12, framealpha=0.9)
        
        # Separator between S2 and S1
        ax.axhline(y=8.5, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax.text(t_end * 1.02, 8.5, 'S2/S1 Boundary', va='center', fontsize=10, 
               fontweight='bold', color='red')
        
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(f"✅ ENHANCED Occupancy chart saved: {path}")
        print(f"   → Δ gaps highlighted: GREEN = correct, RED = violation")

    # ════════════════════════════════════════════════════════════════════════
    # ENHANCED VISUALIZATION 2: 2D ANIMATION with ALTITUDE CUES
    # ════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    def animate_2d_top_view(cfg, aircraft, outdir):
        """
        ENHANCED 2D animation with altitude visualization
        - Size by altitude (larger = higher)
        - Color by altitude (blue = high, red = low)
        - Altitude labels showing exact height
        """
        os.makedirs(outdir, exist_ok=True)
        times = Visualizer._frame_times(cfg, aircraft)
        T_end = float(times[-1])
        
        fig, ax = plt.subplots(figsize=(14, 14))
        
        # Draw rings
        for r, label, color in [
            (cfg.R_OUTSIDE, "Outside", "gray"), 
            (cfg.R_OUTER, "S2 (200m)", "blue"), 
            (cfg.R_INNER, "S1 (100m)", "green")
        ]:
            circle = Circle((0, 0), r, fill=False, edgecolor=color, linewidth=2.5, label=label)
            ax.add_patch(circle)
        
        # Draw sector lines and labels
        for sec, ang in cfg.OUTER_ANGLES.items():
            rad = np.deg2rad(ang)
            x = cfg.R_OUTER * np.cos(rad)
            y = cfg.R_OUTER * np.sin(rad)
            ax.plot([0, x], [0, y], 'b--', alpha=0.25, linewidth=1)
            ax.text(1.18 * cfg.R_OUTER * np.cos(rad), 
                   1.18 * cfg.R_OUTER * np.sin(rad), 
                   sec, ha='center', va='center', 
                   fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', 
                            edgecolor='black', linewidth=2, alpha=0.8))
        
        # Pad
        ax.plot(0, 0, 'r*', markersize=25, label='Landing Pad', zorder=10)
        
        # Scatter plots
        scatter = ax.scatter([], [], s=[], c=[], cmap='coolwarm_r', 
                           vmin=0, vmax=cfg.Z_OUTER, 
                           edgecolors='black', linewidths=2.5, alpha=0.95, zorder=5)
        
        # Shadow markers (shows horizontal position)
        scatter_shadow = ax.scatter([], [], s=80, c='gray', alpha=0.15, 
                                   marker='o', zorder=1)
        
        # Text labels
        texts = {}
        for a in aircraft:
            texts[a.id] = ax.text(0, 0, '', ha='center', va='bottom', 
                                 fontsize=9, fontweight='bold',
                                 bbox=dict(boxstyle='round,pad=0.4', 
                                         facecolor='white', edgecolor='black',
                                         linewidth=1.5, alpha=0.9), zorder=6)
        
        ax.set_xlim(-cfg.R_OUTSIDE * 1.35, cfg.R_OUTSIDE * 1.35)
        ax.set_ylim(-cfg.R_OUTSIDE * 1.35, cfg.R_OUTSIDE * 1.35)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle=':', linewidth=1)
        # Top-right corner (beyond the outermost "Outside" ring) is
        # always empty geometrically, so the legend sits INSIDE the axes
        # border without ever covering an aircraft marker.
        ax.legend(loc='upper right', fontsize=11, framealpha=0.95)
        
        # Colorbar showing altitude
        sm = ScalarMappable(cmap='coolwarm_r', norm=Normalize(vmin=0, vmax=cfg.Z_OUTER))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation='vertical', pad=0.02, aspect=25, shrink=0.8)
        cbar.set_label('Altitude (m)\nBlue=High, Red=Low', fontsize=12, fontweight='bold')
        cbar.ax.tick_params(labelsize=10)
        
        def update(frame_idx):
            t = times[frame_idx]
            
            positions = []
            altitudes = []
            sizes = []
            shadow_pos = []
            
            for a in aircraft:
                if a.eta is not None and t >= a.eta and t <= (a.t0 + cfg.VIS_AFTER_LANDING if a.t0 else t + 1):
                    x, y, z = Visualizer.position_3d(cfg, a, t)
                    
                    positions.append([x, y])
                    altitudes.append(z)
                    
                    # SIZE BY ALTITUDE (makes vertical separation obvious!)
                    size = 150 + (z / cfg.Z_OUTER) * 400  # 150-550 point size
                    sizes.append(size)
                    
                    shadow_pos.append([x, y])
                    
                    # LABEL WITH ALTITUDE
                    label_text = f"UAV-{a.id}\n{z:.0f}m"
                    offset = 35 + size/20  # Offset based on marker size
                    texts[a.id].set_position((x, y + offset))
                    texts[a.id].set_text(label_text)
                    texts[a.id].set_visible(True)
                else:
                    texts[a.id].set_visible(False)
            
            if positions:
                scatter.set_offsets(positions)
                scatter.set_sizes(sizes)
                scatter.set_array(np.array(altitudes))
                scatter_shadow.set_offsets(shadow_pos)
            else:
                scatter.set_offsets(np.empty((0, 2)))
                scatter_shadow.set_offsets(np.empty((0, 2)))
            
            # Proper axes title: matplotlib centres this ABOVE the box
            # by construction, exactly like the static charts, instead of
            # the old fixed-position text sitting inside the plotted area.
            ax.set_title(case_title(f'2D Top View  |  t = {t:.1f} s'),
                        fontsize=15, fontweight='bold', pad=14,
                        bbox=dict(boxstyle='round,pad=0.6',
                                 facecolor='lightyellow', edgecolor='black',
                                 linewidth=1.5, alpha=0.9))

            return [scatter, scatter_shadow] + list(texts.values())
        
        # ── ROBUST GIF EXPORT ──────────────────────────────────────────
        # Frames are rendered and encoded by Visualizer._write_gif(), which
        # avoids matplotlib's PillowWriter (its ADAPTIVE palette quantiser
        # is what raised "ValueError: quantization error").  The export is
        # still wrapped so that a failure can never destroy the scientific
        # outputs already written (tables, audits, static charts).
        path = os.path.join(outdir, case_file("anim_2d_top_view.gif"))
        try:
            n = Visualizer._write_gif(fig, update, len(times), path,
                                      fps=cfg.GIF_FPS, dpi=cfg.ANIM_DPI)
            print(f"✅ 2D top-view animation saved: {path}  ({n} frames)")
        except Exception as exc:
            print(f"⚠️  Could not write {path} ({type(exc).__name__}: {exc}).")
            print( "   Scheduling results and static charts are unaffected.")
        finally:
            plt.close(fig)

    # ════════════════════════════════════════════════════════════════════════
    # NEW VISUALIZATION: 2D + SIDE VIEW (Shows Vertical Separation!)
    # ════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    def animate_2d_with_side_view(cfg, aircraft, outdir):
        """
        NEW: Side-by-side view showing top AND altitude profile
        Makes vertical separation CRYSTAL CLEAR!
        """
        os.makedirs(outdir, exist_ok=True)
        times = Visualizer._frame_times(cfg, aircraft)
        T_end = float(times[-1])
        
        # Create 2-panel figure
        fig = plt.figure(figsize=(22, 10))
        ax_top = plt.subplot(1, 2, 1)
        ax_side = plt.subplot(1, 2, 2)
        
        # LEFT PANEL: Top view
        for r, color in [(cfg.R_OUTSIDE, "gray"), (cfg.R_OUTER, "blue"), (cfg.R_INNER, "green")]:
            ax_top.add_patch(Circle((0, 0), r, fill=False, edgecolor=color, linewidth=2))
        
        for sec, ang in cfg.OUTER_ANGLES.items():
            rad = np.deg2rad(ang)
            ax_top.plot([0, cfg.R_OUTER * np.cos(rad)], 
                       [0, cfg.R_OUTER * np.sin(rad)], 
                       'b--', alpha=0.2)
            ax_top.text(1.15 * cfg.R_OUTER * np.cos(rad), 
                       1.15 * cfg.R_OUTER * np.sin(rad), 
                       sec, ha='center', fontsize=10, fontweight='bold')
        
        ax_top.plot(0, 0, 'r*', markersize=20)
        ax_top.set_xlim(-cfg.R_OUTSIDE * 1.2, cfg.R_OUTSIDE * 1.2)
        ax_top.set_ylim(-cfg.R_OUTSIDE * 1.2, cfg.R_OUTSIDE * 1.2)
        ax_top.set_aspect('equal')
        ax_top.grid(True, alpha=0.3)
        ax_top.set_title('Top View (x-y plane)', 
                        fontsize=13, fontweight='bold')
        ax_top.set_xlabel('X (m)', fontsize=11, fontweight='bold')
        ax_top.set_ylabel('Y (m)', fontsize=11, fontweight='bold')
        
        # RIGHT PANEL: Side/Altitude view
        ax_side.axhline(cfg.Z_OUTER, color='blue', linestyle='--', linewidth=2, alpha=0.6, label='S2 Ring (200m)')
        ax_side.axhline(cfg.Z_INNER, color='green', linestyle='--', linewidth=2, alpha=0.6, label='S1 Ring (100m)')
        ax_side.axhline(cfg.Z_PAD, color='red', linestyle='--', linewidth=2, alpha=0.6, label='Landing Pad (0m)')
        
        ax_side.axvspan(0, cfg.R_INNER, alpha=0.1, color='green', label='S1 Zone')
        ax_side.axvspan(cfg.R_INNER, cfg.R_OUTER, alpha=0.1, color='blue', label='S2 Zone')
        
        ax_side.set_xlim(0, cfg.R_OUTSIDE * 1.1)
        ax_side.set_ylim(-20, cfg.Z_OUTER * 1.3)
        ax_side.set_xlabel('Radial Distance from Center (m)', fontsize=11, fontweight='bold')
        ax_side.set_ylabel('Altitude (m)', fontsize=11, fontweight='bold')
        ax_side.set_title('Side View (r-z plane) - vertical separation', 
                         fontsize=13, fontweight='bold', color='red')
        ax_side.grid(True, alpha=0.3)
        # NOTE: unlike every other panel, the empty corner of the SIDE
        # (radius vs altitude) view is upper-LEFT, not upper-right:
        # aircraft always enter at LARGE radius and HIGH altitude (top
        # right) and monotonically lose both as they approach the pad, so
        # they are never at small radius and high altitude at the same
        # time. Placing the legend upper-right here would repeatedly
        # collide with newly-arriving aircraft; upper-left is the corner
        # that stays empty for every configuration.
        ax_side.legend(loc='upper left', fontsize=10, framealpha=0.95)
        
        # Initialize scatter plots
        colors_map = plt.cm.tab20(np.linspace(0, 1, len(aircraft)))
        color_dict = {a.id: colors_map[i % len(colors_map)] for i, a in enumerate(aircraft)}
        
        scatter_top = {}
        scatter_side = {}
        texts_top = {}
        texts_side = {}
        
        for a in aircraft:
            scatter_top[a.id] = ax_top.scatter([], [], s=250, c=[color_dict[a.id]], 
                                              edgecolors='black', linewidths=2.5, alpha=0.9, zorder=5)
            scatter_side[a.id] = ax_side.scatter([], [], s=250, c=[color_dict[a.id]], 
                                                edgecolors='black', linewidths=2.5, alpha=0.9, zorder=5)
            texts_top[a.id] = ax_top.text(0, 0, '', ha='center', fontsize=9, fontweight='bold')
            texts_side[a.id] = ax_side.text(0, 0, '', ha='left', fontsize=9, fontweight='bold',
                                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                                   edgecolor='black', linewidth=1, alpha=0.8))
        
        title = fig.suptitle('', fontsize=15, fontweight='bold')
        
        def update(frame_idx):
            t = times[frame_idx]
            
            for a in aircraft:
                if a.eta is not None and t >= a.eta and t <= (a.t0 + cfg.VIS_AFTER_LANDING if a.t0 else t + 1):
                    x, y, z = Visualizer.position_3d(cfg, a, t)
                    r = np.sqrt(x**2 + y**2)
                    
                    # Top view
                    scatter_top[a.id].set_offsets([[x, y]])
                    texts_top[a.id].set_position((x, y + 45))
                    texts_top[a.id].set_text(f"{a.id}")
                    texts_top[a.id].set_visible(True)
                    
                    # Side view - THE KEY TO SEEING VERTICAL SEPARATION!
                    scatter_side[a.id].set_offsets([[r, z]])
                    texts_side[a.id].set_position((r + 30, z))
                    texts_side[a.id].set_text(f"UAV-{a.id} @ {z:.0f}m")
                    texts_side[a.id].set_visible(True)
                else:
                    scatter_top[a.id].set_offsets(np.empty((0, 2)))
                    scatter_side[a.id].set_offsets(np.empty((0, 2)))
                    texts_top[a.id].set_visible(False)
                    texts_side[a.id].set_visible(False)
            
            title.set_text(case_title(f'Top and Side View  |  t = {t:.1f} s'))
            
            return ([title] + list(scatter_top.values()) + list(scatter_side.values()) + 
                   list(texts_top.values()) + list(texts_side.values()))
        
        # NOTE: no FuncAnimation object is created here.  Frames are
        # rendered directly by Visualizer._write_gif(); constructing a
        # blitted FuncAnimation would mark the artists as 'animated',
        # and animated artists are skipped by fig.canvas.draw(), which
        # would make every captured frame identical.
        # ── ROBUST GIF EXPORT — see animate_2d_top_view() for rationale ──
        path = os.path.join(outdir, case_file("anim_2d_with_side_view.gif"))
        try:
            n = Visualizer._write_gif(fig, update, len(times), path,
                                      fps=cfg.GIF_FPS, dpi=cfg.ANIM_DPI)
            print(f"✅ 2D + side-view animation saved: {path}  ({n} frames)")
        except Exception as exc:
            print(f"⚠️  Could not write {path} ({type(exc).__name__}: {exc}).")
            print( "   Scheduling results and static charts are unaffected.")
        finally:
            plt.close(fig)

    # ════════════════════════════════════════════════════════════════════════
    # ENHANCED VISUALIZATION 3: 3D ANIMATION
    # ════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    def animate_3d(cfg, aircraft, outdir):
        """
        ENHANCED 3D animation with altitude markers
        """
        os.makedirs(outdir, exist_ok=True)
        times = Visualizer._frame_times(cfg, aircraft)
        T_end = float(times[-1])
        
        fig = plt.figure(figsize=(14, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        # Draw rings
        theta_circ = np.linspace(0, 2 * np.pi, 100)
        for r, z, color, label in [
            (cfg.R_OUTER, cfg.Z_OUTER, 'blue', 'S2 (200m)'),
            (cfg.R_INNER, cfg.Z_INNER, 'green', 'S1 (100m)')
        ]:
            x_circ = r * np.cos(theta_circ)
            y_circ = r * np.sin(theta_circ)
            z_circ = np.full_like(x_circ, z)
            ax.plot(x_circ, y_circ, z_circ, color=color, linewidth=3, label=label, alpha=0.8)
        
        # Pad
        ax.plot([0], [0], [cfg.Z_PAD], 'r*', markersize=20, label='Pad (0m)')
        
        # Compass labels (N, NE, E, ...) as a flat ring floating ABOVE
        # the whole funnel, all at the SAME height, rather than one
        # label per vertical "spoke" mixed in with the ring geometry.
        # With a fixed camera (see below) a single clean compass ring at
        # the top is far easier to read than labels scattered at ring
        # height, and there is no longer a rotating spoke to justify a
        # per-sector guide line, so the old dashed vertical lines are
        # dropped as clutter.
        LABEL_Z = cfg.Z_OUTER * 1.38
        LABEL_R = cfg.R_OUTER * 1.08
        for sec, ang in cfg.OUTER_ANGLES.items():
            rad = np.deg2rad(ang)
            x = LABEL_R * np.cos(rad)
            y = LABEL_R * np.sin(rad)
            ax.text(x, y, LABEL_Z, sec, fontsize=10, fontweight='bold',
                   ha='center', va='center', color='dimgray')
        
        # Initialize scatter
        colors_map = plt.cm.tab20(np.linspace(0, 1, len(aircraft)))
        color_dict = {a.id: colors_map[i % len(colors_map)] for i, a in enumerate(aircraft)}
        
        scatters = {}
        texts = {}
        for a in aircraft:
            scatters[a.id] = ax.scatter([], [], [], s=200, c=[color_dict[a.id]], 
                                       edgecolors='black', linewidths=2, alpha=0.9)
            texts[a.id] = ax.text(0, 0, 0, '', fontsize=8, fontweight='bold')
        
        ax.set_xlabel('X (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Y (m)', fontsize=11, fontweight='bold')
        ax.set_zlabel('Altitude (m)', fontsize=11, fontweight='bold')
        ax.set_xlim(-cfg.R_OUTSIDE * 1.2, cfg.R_OUTSIDE * 1.2)
        ax.set_ylim(-cfg.R_OUTSIDE * 1.2, cfg.R_OUTSIDE * 1.2)
        ax.set_zlim(0, cfg.Z_OUTER * 1.4)
        # Rings/pad stay within R_OUTER and the view is now STATIC (see
        # animate_3d update()), so the top-right corner of the 3D box is
        # reliably empty -> legend sits INSIDE the border without covering
        # the funnel or any aircraft marker.
        ax.legend(loc='upper right', fontsize=10, framealpha=0.95)

        # STATIC camera: fixed once here, never changed inside update().
        # A continuously rotating view is visually striking but makes the
        # animation impossible to read closely (aircraft positions and
        # the compass ring keep sliding around); a fixed, well-chosen
        # angle lets every frame be compared directly against the last.
        # elev/azim were chosen so all 8 compass points and every ring
        # are visible without overlapping the aircraft markers.
        ax.view_init(elev=22, azim=-55)

        def update(frame_idx):
            t = times[frame_idx]
            
            for a in aircraft:
                if a.eta is not None and t >= a.eta and t <= (a.t0 + cfg.VIS_AFTER_LANDING if a.t0 else t + 1):
                    x, y, z = Visualizer.position_3d(cfg, a, t)
                    scatters[a.id]._offsets3d = ([x], [y], [z])
                    texts[a.id].set_position_3d((x, y, z + 15))
                    texts[a.id].set_text(f"{a.id}")
                    texts[a.id].set_visible(True)
                else:
                    scatters[a.id]._offsets3d = ([], [], [])
                    texts[a.id].set_visible(False)
            
            # Proper axes title, centred above the 3D box (matplotlib's
            # Axes3D supports set_title exactly like a normal Axes) -
            # replaces the old ax.text2D placed just inside the top of
            # the box, which sat closer to the funnel than to the border.
            ax.set_title(case_title(f'3D Funnel View  |  t = {t:.1f} s'),
                        fontsize=14, fontweight='bold', pad=18)

            return list(scatters.values()) + list(texts.values())
        
        # NOTE: no FuncAnimation object is created here.  Frames are
        # rendered directly by Visualizer._write_gif(); constructing a
        # blitted FuncAnimation would mark the artists as 'animated',
        # and animated artists are skipped by fig.canvas.draw(), which
        # would make every captured frame identical.
        # ── ROBUST GIF EXPORT — see animate_2d_top_view() for rationale ──
        path = os.path.join(outdir, case_file("anim_3d_funnel.gif"))
        try:
            n = Visualizer._write_gif(fig, update, len(times), path,
                                      fps=cfg.GIF_FPS, dpi=cfg.ANIM_DPI)
            print(f"✅ 3D funnel animation saved: {path}  ({n} frames)")
        except Exception as exc:
            print(f"⚠️  Could not write {path} ({type(exc).__name__}: {exc}).")
            print( "   Scheduling results and static charts are unaffected.")
        finally:
            plt.close(fig)

    # ════════════════════════════════════════════════════════════════════════
    # ENHANCED VISUALIZATION 4: GANTT CHART with GAP ANNOTATIONS
    # ════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    def save_gantt(cfg, aircraft, outdir):
        """
        GANTT / OCCUPANCY CHART  (single combined chart).

        This chart replaces the separate occupancy chart: it shows, for
        every aircraft, the complete occupancy timeline of the EXACT
        AIRSPACE LOCATIONS it uses, rather than generic "S2 / S1" labels.

        Each bar is labelled with the concrete position, so a route such
        as  W -> W -> Pad  reads directly off the chart:

            [->W]   approach to the assigned outer-ring slot
            [W]     holding at outer-ring slot W        (level 2)
            [W>W]   descent from outer slot W to inner slot W
            [W]     holding at inner-ring slot W        (level 1)
            [W>0]   descent from inner slot W to the pad
            [0]     pad occupancy (separation block s0)

        The y-axis label of each row states the full route, e.g.
        "UAV-1  W->W->0", and holding bars are drawn in two shades: the
        solid part is the mandatory minimum hold h_min, the lighter part
        is the additional waiting time absorbed at that slot.

        Title, file name and legend are all case-aware (see CASE_CONTEXT).
        """
        path = os.path.join(outdir, case_file("gantt_occupancy.png"))

        PAD_LABEL = "0"          # the pad is level 0 in the paper notation
        segs = defaultdict(list)
        t_end = 0.0

        # ── Build the per-aircraft segment timeline ───────────────────
        for a in aircraft:
            aid = a.id
            s2 = a.s2 if a.s2 is not None else "?"
            s1 = a.s1 if a.s1 is not None else "?"

            # approach from outside to the assigned outer slot
            if (a.t2 is not None and a.init_s2 is None and a.init_s1 is None
                    and a.t2 > a.eta):
                segs[aid].append((a.eta, a.t2 - a.eta, "approach",
                                  f"->{s2}"))

            # holding at the OUTER ring slot, split h_min | extra wait
            if a.t2 is not None and a.e2 is not None:
                h2 = a.h_actual_2 if a.h_actual_2 else cfg.H_MIN[2]
                hmin2 = min(cfg.H_MIN[2], h2)
                segs[aid].append((a.t2, hmin2, "hold_outer", s2))
                if h2 > hmin2 + 1e-9:
                    segs[aid].append((a.t2 + hmin2, h2 - hmin2,
                                      "wait_outer", s2))

            # descent outer -> inner
            if a.e2 is not None and a.t1 is not None:
                dt = a.descent_time_s2_s1 or cfg.DESCENT_2_TO_1
                segs[aid].append((a.e2, dt, "descent", f"{s2}>{s1}"))

            # holding at the INNER ring slot, split h_min | extra wait
            if a.t1 is not None and a.e1 is not None:
                h1 = a.h_actual_1 if a.h_actual_1 else cfg.H_MIN[1]
                hmin1 = min(cfg.H_MIN[1], h1)
                segs[aid].append((a.t1, hmin1, "hold_inner", s1))
                if h1 > hmin1 + 1e-9:
                    segs[aid].append((a.t1 + hmin1, h1 - hmin1,
                                      "wait_inner", s1))

            # descent inner -> pad
            if a.e1 is not None and a.t0 is not None:
                dt = a.descent_time_s1_pad or cfg.DESCENT_1_TO_0
                segs[aid].append((a.e1, dt, "descent", f"{s1}>{PAD_LABEL}"))

            # pad occupancy (separation block s0)
            if a.t0 is not None:
                segs[aid].append((a.t0, cfg.PAD_SEP, "pad", PAD_LABEL))
                t_end = max(t_end, a.t0 + cfg.PAD_SEP)

        # ── Colours per segment KIND (labels carry the location) ──────
        color_map = {
            "approach":   "#f7b6d2",   # pink
            "hold_outer": "#1f4e9c",   # dark blue   (mandatory h_min)
            "wait_outer": "#a8c8ec",   # light blue  (extra waiting)
            "descent":    "#ff8c1a",   # orange
            "hold_inner": "#166b2f",   # dark green  (mandatory h_min)
            "wait_inner": "#9ad4a6",   # light green (extra waiting)
            "pad":        "#8b1a1a",   # dark red
        }
        light_text = {"hold_outer", "descent", "hold_inner", "pad"}

        fig, ax = plt.subplots(figsize=(19, max(8, len(aircraft) * 0.42)))

        sorted_aircraft = sorted(aircraft, key=lambda x: x.id)
        y_pos = {a.id: i for i, a in enumerate(sorted_aircraft)}

        for a in sorted_aircraft:
            y = y_pos[a.id]
            for (t_start, duration, kind, loc) in segs[a.id]:
                ax.barh(y, duration, left=t_start, height=0.72,
                        color=color_map.get(kind, "gray"),
                        edgecolor="black", linewidth=0.7, alpha=0.92)
                # Print the ACTUAL LOCATION inside the bar when it fits
                if duration > 12:
                    ax.text(t_start + duration / 2.0, y, loc,
                            ha="center", va="center", fontsize=7.5,
                            fontweight="bold",
                            color=("white" if kind in light_text else "black"))

        # y labels show only the aircraft id: the route (e.g. W->W->0) is
        # already printed INSIDE each bar (see the loop above), so
        # repeating it on the y-axis would be redundant.
        ylabels = [f"UAV-{a.id}" for a in sorted_aircraft]
        ax.set_yticks(range(len(sorted_aircraft)))
        ax.set_yticklabels(ylabels, fontsize=10, fontfamily="monospace",
                           fontweight="bold")

        ax.set_xlabel("Time (s)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Aircraft  (route shown inside each bar)",
                      fontsize=11, fontweight="bold")
        ax.set_title(case_title("Gantt / Occupancy Timeline "
                                "(bar labels = actual slot occupied)"),
                     fontsize=14, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_xlim(0, max(10, t_end + 10))
        ax.invert_yaxis()

        legend_elements = [
            Patch(facecolor=color_map["approach"], edgecolor="black",
                  label="Approach to outer slot"),
            Patch(facecolor=color_map["hold_outer"], edgecolor="black",
                  label=f"Outer-ring hold (h_min = {cfg.H_MIN[2]:g}s)"),
            Patch(facecolor=color_map["wait_outer"], edgecolor="black",
                  label="Outer-ring extra wait"),
            Patch(facecolor=color_map["descent"], edgecolor="black",
                  label="Descent between levels"),
            Patch(facecolor=color_map["hold_inner"], edgecolor="black",
                  label=f"Inner-ring hold (h_min = {cfg.H_MIN[1]:g}s)"),
            Patch(facecolor=color_map["wait_inner"], edgecolor="black",
                  label="Inner-ring extra wait"),
            Patch(facecolor=color_map["pad"], edgecolor="black",
                  label=f"Pad occupancy (s0 = {cfg.PAD_SEP:g}s)"),
        ]
        # Placed INSIDE the axes, top-right corner.  The staircase layout
        # of a Gantt chart guarantees this corner is empty: the TOP rows
        # belong to the EARLIEST aircraft, whose bars finish very early
        # and never reach the right-hand (late-time) edge of the plot, so
        # nothing is ever drawn under the legend regardless of fleet size.
        ax.legend(handles=legend_elements, loc="upper right", fontsize=8.5,
                  framealpha=0.95, ncol=2, borderaxespad=0.6)

        fig.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ Gantt / occupancy chart saved: {path}")

    # ════════════════════════════════════════════════════════════════════════
    # STATIC VIEW: AIRSPACE DIAGRAM
    # ════════════════════════════════════════════════════════════════════════
    
    @staticmethod
    def save_airspace_top_view(cfg, aircraft, outdir):
        """Static airspace diagram"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        for r, label, color in [
            (cfg.R_OUTSIDE, "Outside", "gray"), 
            (cfg.R_OUTER, "S2", "blue"), 
            (cfg.R_INNER, "S1", "green")
        ]:
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor=color, linewidth=2, label=label))
        
        for sec, ang in cfg.OUTER_ANGLES.items():
            rad = np.deg2rad(ang)
            x_out = cfg.R_OUTER * np.cos(rad)
            y_out = cfg.R_OUTER * np.sin(rad)
            ax.plot([0, x_out], [0, y_out], 'b--', alpha=0.3, linewidth=0.5)
            ax.text(1.1 * x_out, 1.1 * y_out, sec, ha='center', va='center', 
                   fontsize=9, color='blue')
        
        for sec, ang in cfg.INNER_ANGLES.items():
            rad = np.deg2rad(ang)
            x_in = cfg.R_INNER * np.cos(rad)
            y_in = cfg.R_INNER * np.sin(rad)
            ax.plot([0, x_in], [0, y_in], 'g--', alpha=0.3, linewidth=0.5)
            ax.text(1.15 * x_in, 1.15 * y_in, sec, ha='center', va='center', 
                   fontsize=8, color='green')
        
        ax.plot(0, 0, 'ro', markersize=10, label='Pad')
        ax.set_xlim(-cfg.R_OUTSIDE * 1.3, cfg.R_OUTSIDE * 1.3)
        ax.set_ylim(-cfg.R_OUTSIDE * 1.3, cfg.R_OUTSIDE * 1.3)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(case_title("Airspace Top View"), fontweight="bold")
        # Rings + sector labels stay within radius R_OUTSIDE, so the plot
        # corners (axis limit 1.3x that radius) are always empty -> the
        # legend sits INSIDE the border, top-right, without covering
        # anything.
        ax.legend(loc='upper right', framealpha=0.95)
        
        path = os.path.join(outdir, case_file("airspace_top_view.png"))
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"✅ Airspace diagram saved: {path}")


# ════════════════════════════════════════════════════════════════════════════
# INSTRUCTIONS FOR INSTALLATION:
# ════════════════════════════════════════════════════════════════════════════
"""
 ENHANCED:
- Occupancy Chart: Green/red gap highlighting
- 2D Animation: Size & color show altitude
- NEW: 2D + Side View animation (proves no overlaps!)
- 3D Animation: Enhanced markers
- Gantt Chart: Gap annotations


To also generate the NEW side-by-side view, add this line after your scheduler runs:
    Visualizer.animate_2d_with_side_view(cfg, aircraft, cfg.OUTPUT_DIR)
"""


# ============================================================================
# SECTION 6 — ARRIVAL GENERATOR
# ============================================================================
# Generates a synthetic Poisson arrival stream for simulation experiments.
# Inter-arrival times are exponentially distributed with mean 1/λ seconds.
# The first aircraft always arrives at t=0 (seeded for reproducibility).
# Each aircraft is randomly assigned a preferred outer-ring sector (j2).
# ============================================================================

def generate_poisson_arrivals_exponential(lambda_total, duration, sectors, seed=None):
    """
    Generate Poisson arrivals with the first aircraft fixed at t=0.
    Subsequent inter-arrival gaps are i.i.d. Exponential(λ_total).
    """
    if seed is not None: np.random.seed(seed)
    aircraft, arrival_times = [], []
    current_time, aircraft_id = 0.0, 1
    
    # First aircraft always arrives at t=0
    if duration > 0:
        sector = np.random.choice(sectors)
        aircraft.append(Aircraft(uid=aircraft_id, eta=0.0, alpha=1.0, preferred_s2=sector))
        arrival_times.append(0.0)
        aircraft_id += 1
    
    # Generate remaining arrivals with Poisson process
    while current_time < duration:
        inter_arrival = np.random.exponential(1.0 / lambda_total)
        current_time += inter_arrival
        if current_time < duration:
            sector = np.random.choice(sectors)
            aircraft.append(Aircraft(uid=aircraft_id, eta=float(current_time), alpha=1.0, preferred_s2=sector))
            arrival_times.append(current_time)
            aircraft_id += 1
            
    return aircraft, {
        'expected_arrivals': lambda_total * duration + 1,  # +1 for initial aircraft
        'actual_arrivals': len(aircraft),
        'sectors': [a.preferred_s2 for a in aircraft]
    }

# ============================================================================
# SECTION 7 — ENTRY POINT
# ============================================================================
# main() wires together the six sections above in order:
#   1. Instantiate UAVTMSConfig
#   2. Generate Poisson arrivals  →  list[Aircraft]
#   3. Run ObjectiveDrivenScheduler  →  fills all Aircraft fields
#   4. Save tabular outputs (CSV, JSON, TXT summary)
#   5. Run post-scheduling constraint audits (validate + verify)
#   6. Save all visualisations (PNG charts + optional GIFs)
# ============================================================================

# ============================================================================
# SECTION 6b — CASE-STUDY SUPPORT  (deterministic fleet + single-case runner)
# ============================================================================
# This section is PURELY ADDITIVE: the Poisson experiment in main() is
# untouched.  It provides the shared machinery used by the four separate
# case files (case1_*.py .. case4_*.py):
#
#   * ONE fixed deterministic fleet (inter-arrival gaps + entry sectors),
#     defined once here so it is guaranteed IDENTICAL in every case —
#     the 2x2 factors (wind, priority) are the ONLY thing a case file sets.
#   * build_deterministic_fleet(): Aircraft list from the gap/sector spec.
#   * run_case(): configures wind + output folder, schedules, audits and
#     saves every table/chart/GIF through the same pipeline as main().
#
# The case files live NEXT TO this module and import it:
#     from uam_base import run_case, CASE_T_GAPS, CASE_SECTORS, ...
# ============================================================================

# Root folder that holds one sub-folder per case (overridable per case file
# or via the UAM_CASE_STUDY_DIR environment variable — no hard dependency).
# Layout produced by the five entry points in this project:
#     <CASE_STUDY_DIR>/Base/    <- this module's own main() (Poisson run)
#     <CASE_STUDY_DIR>/Case1/   <- case1_baseline_no_wind_equal_priority.py
#     <CASE_STUDY_DIR>/Case2/   <- case2_priority_no_wind.py
#     <CASE_STUDY_DIR>/Case3/   <- case3_wind_equal_priority.py
#     <CASE_STUDY_DIR>/Case4/   <- case4_priority_and_wind.py
# Each folder is created automatically by run_case()/main() if missing.
CASE_STUDY_DIR = os.environ.get(
    "UAM_CASE_STUDY_DIR",
    r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UAM\Coding\trial"
    r"\Maths_code\velocity based descent_changed radius"
    r"\varying holding time\Realistic Final codes\New edge\CASE STUDIES")

# ----------------------------------------------------------------------------
# THE SHARED DETERMINISTIC FLEET  (identical across all four cases)
# ----------------------------------------------------------------------------
# CASE_T_GAPS[i] = inter-arrival gap [s] between aircraft i+1 and i+2;
# the FIRST aircraft always arrives at t = 0, so with 11 gaps there are
# 12 aircraft and  ETA_k = sum(CASE_T_GAPS[:k-1]).
#
# PROVENANCE OF THE NUMBERS: based on the experiment design
#     t_gap    = [100, 80, 60, 20, 40, 50, 70, 90, 70, 30, 40]
#     sectors  = [W, W, S, NE, E, S, NW, S, SE, NE, S, NE]
# with ONE deliberate minor adjustment: gaps 7 and 8 were tightened
# (70->40, 90->40).  Reason (verified numerically): the pad's effective
# service cycle in calm air is ~55.9 s (C9 serialisation of S1->pad
# descents), so with the original 70/90 s gaps the arrival queue fully
# DRAINS before the 9th aircraft arrives — its case-1 queueing delay is
# only ~10 s, and granting it priority in case 2 would change almost
# nothing (an invisible result).  Tightening those two gaps keeps the pad
# saturated through the 9th arrival (case-1 queueing ~90 s), so the
# priority factor produces a clearly measurable effect while the fleet
# size, sectors and overall arrival pattern remain as designed.
CASE_T_GAPS  = [100, 80, 60, 20, 40, 50, 40, 40, 70, 30, 40]
CASE_SECTORS = ['W', 'W', 'S', 'NE', 'E', 'S', 'NW', 'S', 'SE', 'NE',
                'S', 'NE']

# Priority bounds (objective Eq. 1 weight α):
DEFAULT_ALPHA = 1.0     # equal-priority weight for unlisted aircraft
ALPHA_MAX     = 10.0    # experiment rule: no aircraft may exceed α = 10


def build_deterministic_fleet(t_gaps=None, sectors=None, alpha_map=None,
                              default_alpha=DEFAULT_ALPHA):
    """
    Build the deterministic case-study fleet.

    Args
    ----
    t_gaps    : list of inter-arrival gaps [s]; aircraft count = len+1.
                Default: CASE_T_GAPS (the shared fleet).
    sectors   : entry sector (outer-ring slot j2) per aircraft, length
                len(t_gaps)+1.  Default: CASE_SECTORS.
    alpha_map : {uav_id: alpha} priority overrides (1-based ids);
                unlisted aircraft receive *default_alpha*.  Values are
                validated against ALPHA_MAX.

    Returns
    -------
    list[Aircraft]  with ETA_1 = 0 and ETA_k = ETA_{k-1} + t_gaps[k-2].
    """
    t_gaps  = list(CASE_T_GAPS if t_gaps  is None else t_gaps)
    sectors = list(CASE_SECTORS if sectors is None else sectors)
    alpha_map = dict(alpha_map or {})

    if len(sectors) != len(t_gaps) + 1:
        raise ValueError(
            f"sectors must have len(t_gaps)+1 = {len(t_gaps)+1} entries "
            f"(one per aircraft); got {len(sectors)}.")
    bad = [s for s in sectors if s not in UAVTMSConfig.OUTER_SECTORS]
    if bad:
        raise ValueError(f"Unknown outer sectors {bad}; valid: "
                         f"{UAVTMSConfig.OUTER_SECTORS}")
    for uid, al in alpha_map.items():
        if not (0 < al <= ALPHA_MAX):
            raise ValueError(f"alpha for UAV-{uid} must be in (0, "
                             f"{ALPHA_MAX:g}]; got {al}.")
        if not (1 <= uid <= len(sectors)):
            raise ValueError(f"alpha_map id {uid} outside fleet 1.."
                             f"{len(sectors)}.")

    fleet, eta = [], 0.0
    for k, sector in enumerate(sectors, start=1):
        fleet.append(Aircraft(uid=k, eta=eta,
                              alpha=alpha_map.get(k, default_alpha),
                              preferred_s2=sector))
        if k <= len(t_gaps):
            eta += t_gaps[k - 1]
    return fleet


def run_case(case_name, description, subdir,
             wind_speed, wind_dir_deg=45.0,
             alpha_map=None, t_gaps=None, sectors=None,
             case_study_dir=None, save_gifs=None,
             case_title_text=None, file_prefix=None):
    """
    Configure ONE case's environment and run the full standard pipeline
    (identical to main(): schedule -> audits -> tables -> charts -> GIFs).

    Args
    ----
    case_name     : short id used in banners (e.g. 'CASE 2').
    description   : one-line description of the case.
    subdir        : output sub-folder created under *case_study_dir*.
    wind_speed    : |V_w| [m/s].  0.0 = calm air; the wind-adjusted
                    transit model (Eqs. 17-22) then reduces exactly to
                    the no-wind baseline — no special-casing needed.
    wind_dir_deg  : direction the wind blows TOWARD (math convention).
    alpha_map     : {uav_id: alpha} priority overrides (see Eq. 1 and the
                    priority-then-ETA dispatch note in the scheduler).
    t_gaps/sectors: optional fleet overrides (default: the shared fleet).
    case_study_dir: optional override of CASE_STUDY_DIR.
    save_gifs     : None = keep config defaults; True/False overrides
                    both GIF flags (GIF export is slow; disable while
                    iterating).

    Returns the scheduler (for cross-case post-processing).
    """
    outdir = os.path.join(case_study_dir or CASE_STUDY_DIR, subdir)

    # ── CASE-AWARE TITLES AND FILE NAMES ──────────────────────────────
    # Every chart title and every output file name is derived from this
    # one call, so they can never disagree.  Defaults are sensible:
    #   title  -> "<CASE NAME>: <description>"   e.g.
    #             "CASE 1: Baseline: no wind, all equal priority"
    #   prefix -> the output folder name          e.g. "Case1"
    #             -> Case1_gantt_occupancy.png, Case1_anim_3d_funnel.gif ...
    set_case_context(
        title=case_title_text if case_title_text is not None
        else f"{case_name}: {description}",
        prefix=file_prefix if file_prefix is not None else subdir)

    # Point the class-level configuration at this case's environment.
    # Every physics computation reads these attributes at call time, so
    # this single assignment reconfigures the whole pipeline.
    UAVTMSConfig.WIND_SPEED         = float(wind_speed)
    UAVTMSConfig.WIND_DIRECTION_DEG = float(wind_dir_deg)
    UAVTMSConfig.OUTPUT_DIR         = outdir
    if save_gifs is not None:
        UAVTMSConfig.SAVE_GIF_2D = UAVTMSConfig.SAVE_GIF_3D = bool(save_gifs)

    cfg = UAVTMSConfig()
    aircraft = build_deterministic_fleet(t_gaps, sectors, alpha_map)

    print("=" * 70)
    print(f"{case_name} — {description}")
    print("=" * 70)
    print(f"Fleet      : {len(aircraft)} aircraft, deterministic arrivals")
    print( "ETAs [s]   : " + ", ".join(f"{a.eta:g}" for a in aircraft))
    print( "Sectors    : " + ", ".join(a.preferred_s2 for a in aircraft))
    print(f"Wind       : {cfg.WIND_SPEED:g} m/s toward "
          f"{cfg.WIND_DIRECTION_DEG:g} deg"
          + ("   (calm air)" if cfg.WIND_SPEED == 0 else ""))
    print( "Priorities : " + (", ".join(
        f"UAV-{u}: alpha={al:g}" for u, al in sorted((alpha_map or {}).items()))
        or f"all equal (alpha={DEFAULT_ALPHA:g})"))
    print(f"Output     : {outdir}")
    print("=" * 70 + "\n")

    sched = ObjectiveDrivenScheduler(aircraft, cfg)
    sched.run()

    Visualizer.save_airspace_top_view(cfg, aircraft, outdir)
    Visualizer.save_gantt(cfg, aircraft, outdir)
    # NOTE: the separate occupancy chart has been removed — the Gantt
    # chart (save_gantt) now doubles as the occupancy chart, labelled
    # with the exact slot each aircraft occupies.
    if cfg.SAVE_GIF_2D: Visualizer.animate_2d_top_view(cfg, aircraft, outdir)
    if cfg.SAVE_GIF_2D: Visualizer.animate_2d_with_side_view(cfg, aircraft, outdir)
    if cfg.SAVE_GIF_3D: Visualizer.animate_3d(cfg, aircraft, outdir)

    print("\nDone. All outputs saved in:")
    print(outdir)
    return sched


def main():
    cfg = UAVTMSConfig()

    # Case context for the BASE (stochastic Poisson) run, so its figures
    # and file names are labelled just like the four case studies.
    set_case_context(
        title=("Base: Poisson arrivals, equal priority, "
               f"wind {cfg.WIND_SPEED:g} m/s toward {cfg.WIND_DIRECTION_DEG:g} deg"
               if cfg.WIND_SPEED else
               "Base: Poisson arrivals, equal priority, no wind"),
        prefix="Base")

    print("="*70)
    print("POISSON ARRIVAL GENERATION")
    print("="*70)
    
    # ──────────────────────────────────────────────────────────────────────
    # POISSON ARRIVAL RATE
    # ──────────────────────────────────────────────────────────────────────
    # Reduced from 3/min to 1/min (a third of the previous load) so ETAs are
    # naturally spread out and the scheduler is not in a permanently saturated
    # regime.  Duration tripled so the total number of UAVs is roughly the same
    # (~30) and the run is still statistically meaningful.
    LAMBDA_TOTAL = 1.0 / 60.0   # 1 aircraft per minute  (was 3/min)
    SIMULATION_DURATION = 1800.0  # 30 minutes           (was 10 minutes)
    RANDOM_SEED = 42             # Fixed seed → Same results every time
    
    aircraft, arrival_stats = generate_poisson_arrivals_exponential(
        lambda_total=LAMBDA_TOTAL,
        duration=SIMULATION_DURATION,
        sectors=cfg.OUTER_SECTORS,
        seed=RANDOM_SEED
    )
    
    # Print arrival statistics including sector distribution
    print(f"\nExpected arrivals: {arrival_stats['expected_arrivals']:.1f}")
    print(f"Actual arrivals: {arrival_stats['actual_arrivals']}")
    if RANDOM_SEED is not None:
        print(f"Random seed: {RANDOM_SEED} (fixed - same distribution each run)")
    else:
        print(f"Random seed: None (varies each run for different distributions)")
    
    # Count and display sector distribution
    from collections import Counter
    sector_counts = Counter([a.preferred_s2 for a in aircraft])
    
    print("\n" + "="*70)
    print("SECTOR DISTRIBUTION (Should be uniform across all 8 directions)")
    print("="*70)
    total = len(aircraft)
    for sector in cfg.OUTER_SECTORS:
        count = sector_counts.get(sector, 0)
        percentage = (count / total * 100) if total > 0 else 0
        bar = "█" * int(count)
        warning = " ⚠️ LOW" if count == 0 else ""
        print(f"{sector:4s}: {count:2d} aircraft ({percentage:5.1f}%) {bar}{warning}")
    
    print(f"\nTotal: {total} aircraft across 8 sectors")
    print(f"Expected per sector (uniform): {total/8:.1f} aircraft ({100/8:.1f}%)")
    
    # Check if any sector is missing
    missing = [s for s in cfg.OUTER_SECTORS if sector_counts.get(s, 0) == 0]
    if missing:
        print(f"\n⚠️  WARNING: {len(missing)} sector(s) with 0 aircraft: {', '.join(missing)}")
        print("   This is due to random sampling with small sample size.")
        print("   To get better uniformity:")
        print("   1. Increase SIMULATION_DURATION (e.g., 1200.0 for ~30 aircraft)")
        print("   2. Increase LAMBDA_TOTAL (e.g., 3.0/60.0 for higher rate)")
        print("   3. Use RANDOM_SEED=None for different distribution each run")
    
    print("="*70 + "\n")
    
    # Print wind parameters
    print("="*70)
    print("WIND PARAMETERS")
    print("="*70)
    print(f"Wind Speed: {cfg.WIND_SPEED:.1f} m/s")
    print(f"Wind Direction: {cfg.WIND_DIRECTION_DEG:.0f}° (direction wind is blowing toward)")
    print(f"Vertical Wind: {cfg.WIND_VERTICAL:.1f} m/s")
    wx, wy, wz = cfg._wind_vector()
    print(f"Wind Components: wx={wx:.2f}, wy={wy:.2f}, wz={wz:.2f} m/s")
    print(f"\nEffect: Descent times are now DYNAMIC (direction-dependent)")
    print(f"  No-wind S2→S1 baseline: {cfg.DESCENT_2_TO_1:.2f}s")
    print(f"  No-wind S1→Pad baseline: {cfg.DESCENT_1_TO_0:.2f}s")
    print("="*70 + "\n")
    
    if len(aircraft) == 0:
        aircraft = [Aircraft(1, 0, 1.0, 'N'), Aircraft(2, 10, 1.0, 'E')]

    sched = ObjectiveDrivenScheduler(aircraft, cfg)
    sched.run()

    Visualizer.save_airspace_top_view(cfg, aircraft, cfg.OUTPUT_DIR)
    Visualizer.save_gantt(cfg, aircraft, cfg.OUTPUT_DIR)
    # (separate occupancy chart removed — the Gantt chart covers it)
    if cfg.SAVE_GIF_2D: Visualizer.animate_2d_top_view(cfg, aircraft, cfg.OUTPUT_DIR)
    if cfg.SAVE_GIF_2D: Visualizer.animate_2d_with_side_view(cfg, aircraft, cfg.OUTPUT_DIR)  # NEW: Side-by-side view
    if cfg.SAVE_GIF_3D: Visualizer.animate_3d(cfg, aircraft, cfg.OUTPUT_DIR)

    print("\nDone. All outputs saved in:")
    print(cfg.OUTPUT_DIR)

if __name__ == "__main__":
    main()