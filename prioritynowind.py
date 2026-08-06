# -*- coding: utf-8 -*-
"""
============================================================================
CASE 2 — PRIORITY ONLY:  deterministic arrivals, NO wind, ONE priority eVTOL
============================================================================
Factors of the 2x2 case-study design isolated in this file:
    WIND     : OFF (V_w = 0 m/s, identical to case 1)
    PRIORITY : ON  — UAV-9 (a LATE-STAGE arrival, 9th of 12, ETA = 430 s,
               entering from sector SE) is designated high-priority with
               alpha = 5.

WHY UAV-9 / WHY alpha = 5
  * A late-stage aircraft is chosen deliberately: by the time it arrives
    the pad queue is fully developed, so priority produces a measurable
    queue-jump (in case 1 this aircraft suffers ~90 s of queueing).
  * alpha enters the model in two consistent ways:
      (1) it weights UAV-9's delay in the objective (paper Eq. 1),
      (2) in the sequential dispatch it grants RESOURCE-CLAIMING
          precedence (higher-alpha aircraft are scheduled first), which
          is how the greedy realises the weighted objective — an exact
          solver would likewise land the high-alpha aircraft earlier
          because each second of its delay costs alpha times more.
    NOTE: the resulting SCHEDULE is the same for any alpha > 1 (only the
    precedence matters to the greedy); the alpha VALUE scales UAV-9's
    contribution to J.  alpha = 5 keeps J interpretable; the experiment
    cap is alpha <= 10 (enforced by uam_base.ALPHA_MAX).
  * No FCFS constraint is imposed anywhere: earlier low-priority
    arrivals may still land BEFORE UAV-9 wherever a feasible pad gap
    exists ahead of its booking (the model's ordering binaries stay
    free) — only genuinely conflicting traffic is displaced.

Run:   python prioritynowind.py
Output: <CASE_STUDY_DIR>/Case2/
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
CASE_NAME      = "CASE 2"
DESCRIPTION    = "Priority only: UAV-9 alpha=5 (late-stage eVTOL), no wind"
CASE_TITLE     = ("Case 2: Priority eVTOL (UAV-9, alpha=5), no wind "
                  "(constant descent speed)")
WIND_SPEED     = 0.0            # [m/s]  calm air (identical to case 1)
PRIORITY_UAV   = 9              # late-stage aircraft (9th of 12)
PRIORITY_ALPHA = 5.0            # objective weight; must be <= ALPHA_MAX (10)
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
             wind_speed=WIND_SPEED, alpha_map=ALPHA_MAP,
             case_study_dir=CASE_STUDY_DIR,
             case_title_text=CASE_TITLE, file_prefix=FILE_PREFIX)