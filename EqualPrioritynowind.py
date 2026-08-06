# -*- coding: utf-8 -*-
"""
============================================================================
CASE 1 — BASELINE:  deterministic arrivals, NO wind, ALL EQUAL priority
============================================================================
Factors of the 2x2 case-study design isolated in this file:
    WIND     : OFF  (V_w = 0 m/s -> the wind-adjusted transit model,
               paper Eqs. 17-22, reduces exactly to the calm-air baseline,
               i.e. a constant descent speed on every leg)
    PRIORITY : OFF  (every aircraft has alpha = 1, so the priority-then-
               ETA dispatch reduces exactly to plain ETA order and the
               objective Eq. 1 is the plain average delay)

Everything else — the fleet (12 aircraft, deterministic inter-arrival
gaps and entry sectors), the airspace geometry, and every constraint
C1-C9 of the mathematical model — is IDENTICAL across the four case
files, so any difference in the results of cases 2-4 relative to this
run is attributable purely to the factor(s) they switch on.

Run:    python EqualPrioritynowind.py
Output: <CASE STUDIES>/Case1/   (charts, animations and tables, all
        named and titled with the case tag defined below)
============================================================================
"""

import os
import sys

# ---------------------------------------------------------------------------
# LOCATE THE SHARED ENGINE  (uam_base.py)
# ---------------------------------------------------------------------------
# This case file lives in its OWN folder (e.g. ".../CASE STUDIES/Case1/"),
# separate from the shared scheduler, which lives in a SIBLING "Base"
# folder:
#
#     CASE STUDIES/
#         Base/     <- uam_base.py  (scheduler, solver, visualiser)
#         Case1/    <- THIS file (+ its own results, written alongside it)
#         Case2/
#         Case3/
#         Case4/
#
# The sibling folder is located dynamically from this file's own path, so
# the whole "CASE STUDIES" folder can be moved or renamed as a unit without
# editing any hardcoded path.  Override with the UAM_ENGINE_DIR environment
# variable if uam_base.py is kept somewhere else.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_DIR = os.environ.get(
    "UAM_ENGINE_DIR", os.path.join(os.path.dirname(_THIS_DIR), "Base"))
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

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
CASE_NAME   = "CASE 1"
DESCRIPTION = "Baseline: no wind, all equal priority"
CASE_TITLE  = "Case 1: Equal priority, no wind (constant descent speed)"
WIND_SPEED  = 0.0     # [m/s]  calm air
ALPHA_MAP   = {}      # empty -> every aircraft keeps alpha = 1 (equal)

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
             wind_speed=WIND_SPEED, alpha_map=ALPHA_MAP,
             case_study_dir=CASE_STUDY_DIR,
             case_title_text=CASE_TITLE, file_prefix=FILE_PREFIX)