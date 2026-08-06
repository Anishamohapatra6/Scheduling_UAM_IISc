# -*- coding: utf-8 -*-
"""
============================================================================
CASE 3 — WIND ONLY:  deterministic arrivals, wind ON, ALL EQUAL priority
============================================================================
Factors of the 2x2 case-study design isolated in this file:
    WIND     : ON — constant wind of 1 m/s blowing TOWARD 90 deg.
               NOTE ON THE ANGLE CONVENTION: the model uses the maths
               convention (0 deg = East, 90 deg = North), the same one
               used by OUTER_ANGLES, so 90 deg means the wind blows
               toward the NORTH.  Through the wind-adjusted transit model
               (paper Eqs. 17-22) every descent time becomes DIRECTION-
               DEPENDENT: legs moving with the wind (approaches from the
               south-west half) speed up, legs moving against it
               (north-east half) slow down.
    PRIORITY : OFF (all alpha = 1, identical to case 1)

Compared with case 1 (identical fleet, calm air), the direction-dependent
transit times change each aircraft's earliest feasible touchdown and the
resulting contention pattern, which shifts individual delays and can
reorder the landing sequence — the isolated effect of wind.

Run:   python windequalpriority.py
Output: <CASE_STUDY_DIR>/Case3/
============================================================================
"""

import os
import sys

# ---------------------------------------------------------------------------
# LOCATE THE SHARED ENGINE  (uam_base.py)
# ---------------------------------------------------------------------------
# This case file lives in its OWN folder (e.g. ".../CASE STUDIES/Case1/"),
# separate from the shared scheduler, which lives in a SIBLING "Base" folder:
#
#     CASE STUDIES/
#         Base/     <- uam_base.py  (scheduler, solver, visualiser)
#         Case1/    <- THIS file (+ its own results, written alongside it)
#         Case2/  Case3/  Case4/
#
# The sibling folder is located dynamically from this file's own path, so the
# whole "CASE STUDIES" folder can be moved or renamed as a unit without
# editing any hardcoded path.  Override with the UAM_ENGINE_DIR environment
# variable if uam_base.py is kept somewhere else.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_DIR = os.environ.get(
    "UAM_ENGINE_DIR", os.path.join(os.path.dirname(_THIS_DIR), "Base"))
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from uam_base import run_case

# ---------------------------------------------------------------------------
# Case definition (the ONLY thing this file decides)
# ---------------------------------------------------------------------------
CASE_NAME    = "CASE 3"
DESCRIPTION  = "Wind only: 1 m/s toward 90 deg (North), all equal priority"
CASE_TITLE   = ("Case 3: Equal priority, wind 1 m/s toward 90 deg (North) "
                "— wind-adjusted descent speed")
WIND_SPEED   = 1.0     # [m/s]
WIND_DIR_DEG = 90.0    # maths convention: 0=East, 90=North
ALPHA_MAP    = {}      # all equal priority

# ---------------------------------------------------------------------------
# SELF-LOCATING OUTPUT FOLDER + CASE-AWARE NAMING
# ---------------------------------------------------------------------------
# Results land in THIS file's own folder.  FILE_PREFIX tags every output file
# produced for this case (e.g. Case1_gantt_occupancy.png), and CASE_TITLE is
# printed as the first title line of every chart and animation.
# ---------------------------------------------------------------------------
SUBDIR         = os.path.basename(_THIS_DIR)
CASE_STUDY_DIR = os.path.dirname(_THIS_DIR)
FILE_PREFIX    = SUBDIR

if __name__ == "__main__":
    run_case(CASE_NAME, DESCRIPTION, SUBDIR,
             wind_speed=WIND_SPEED, wind_dir_deg=WIND_DIR_DEG,
             alpha_map=ALPHA_MAP,
             case_study_dir=CASE_STUDY_DIR,
             case_title_text=CASE_TITLE, file_prefix=FILE_PREFIX)