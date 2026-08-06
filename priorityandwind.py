# -*- coding: utf-8 -*-
"""
============================================================================
CASE 4 — COMBINED:  deterministic arrivals, wind ON, ONE priority eVTOL
============================================================================
Factors of the 2x2 case-study design combined in this file:
    WIND     : ON — 1 m/s toward 90 deg (North; maths convention
               0=East, 90=North), identical to case 3.
    PRIORITY : ON — UAV-9 (late-stage arrival, 9th of 12, sector SE)
               with alpha = 5, identical to case 2.

This case shows the INTERACTION of the two factors: UAV-9's priority
queue-jump now happens under direction-dependent transit times, so both
its own saving and the displacement of the other aircraft differ from
case 2, because the wind changes which pad gap UAV-9 can claim.

Run:   python priorityandwind.py
Output: <CASE_STUDY_DIR>/Case4/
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
CASE_NAME      = "CASE 4"
DESCRIPTION    = "Combined: wind 1 m/s toward 90 deg (North) + UAV-9 alpha=5"
CASE_TITLE     = ("Case 4: Priority eVTOL (UAV-9, alpha=5) + wind 1 m/s "
                  "toward 90 deg (North) — wind-adjusted descent speed")
WIND_SPEED     = 1.0            # [m/s]
WIND_DIR_DEG   = 90.0           # maths convention: 0=East, 90=North
PRIORITY_UAV   = 9              # same priority aircraft as case 2
PRIORITY_ALPHA = 5.0            # same weight as case 2 (cap: 10)
ALPHA_MAP      = {PRIORITY_UAV: PRIORITY_ALPHA}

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