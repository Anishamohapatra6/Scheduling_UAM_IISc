# UAM Scheduling

# Introduction

This work proposes a real-time, priority-aware UAS arrival-planning framework for multi-layer UTM terminal airspace represented as a funnel of concentric rings, discrete holding slots, connecting edges, and a landing pad. Managing dense arrivals is challenging because terminal resources are limited and UAS must remain spatially and temporally separated throughout their approaches. New arrivals, wind disturbances, and emergency landing requests further require rapid replanning beyond conventional landing-pad sequencing. To achieve computational tractability, the framework employs a greedy planning method that first establishes a priority-aware landing order and then plans the UAS sequentially. For each UAS, the method determines its slot assignments, traversal path, landing time, and slot entry and exit times while treating previously planned trajectories as fixed. Spatial and temporal constraints prevent conflicts on holding slots, connecting edges, and the landing pad. Within a rolling-horizon implementation, the framework incorporates new arrivals, reactively adjusts plans affected by wind disturbances, and prioritizes emergency UAS without altering completed operations. Computational results show that the method generates and updates feasible, conflict-free arrival plans within operational time limits while providing expedited landing access to emergency UAS. The results demonstrate the suitability of the proposed framework for responsive and safety-critical arrival management in dynamic multi-layer UTM environments. Video link: (https://youtu.be/F9IP1dz-9PE)

Code for Urban Air Mobility (UAM) eVTOL arrival scheduling.

## Paper

**Real-time Priority-aware UAS Arrival Planning Framework for Multi-layer UTM**  
Submitted to the *AIAA Journal of Aerospace Information Systems* (under review).  
Preprint: [arXiv:2611.28459](https://arxiv.org/abs/2611.28459)

## Case Studies

| Case | File | Description |
|---|---|---|
| 1 | `EqualPrioritynowind.py` | Equal priority for all eVTOLs, no wind |
| 2 | `prioritynowind.py` | Priority scheduling, no wind |
| 3 | `windequalpriority.py` | Wind of 1 m/s in the NE direction, equal priority for all eVTOLs |
| 4 | `priorityandwind.py` | Wind, with one random eVTOL (eVTOL 14 in this case) given higher priority |

## Ablation Studies

| File | Description |
|---|---|
| `base.py` | Base code for the ablation study |
| `poisson.py` | Ablation study with a modified Poisson distribution |
| `van.py` | Ablation study with a modified Van distribution |

## Three-Layer Configuration

| File | Description |
|---|---|
| `base_3layers.py` | Base code for three layers |
| `uam_base_3layers.py` | UAM base code for three layers |
| `poisson_3layer.py` | Poisson distribution with three layers and T = 75 s |

## Shared Code

| File | Description |
|---|---|
| `uam_base.py` | UAM base code used by the case studies |

## Notes for Running the Code

1. Make sure Gurobi is installed and called properly.
2. Change the location for storing the results.
3. Keep the code files in the same folder, then run the required file, for example:

   ```bash
   python EqualPrioritynowind.py
   ```

## Author

**Anisha Mohapatra**  
Research Project Associate  
AIRL, IISc
