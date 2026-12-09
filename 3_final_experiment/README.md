# 3. The final experiment: how far can each interaction range shrink?

This is the experiment of the report. A school of 20 agents swims in a striped light field. Each agent senses only the light at its own position, and that light sets its speed. We ask how far the repulsion, orientation and attraction ranges can be shortened before the school no longer finds the dark region better than solitary agents do.

## What is here

| File or folder | What it is |
|---|---|
| [`shiner_model.py`](shiner_model.py) | **The final model.** The validated school model of [`../1_school_model/`](../1_school_model/) plus the light field (`LightImplementation`) and the speed rule (`speedAt`). Light is on by default; with `lightField=None` it gives exactly the same fish as the model without light. |
| [`Visualisation.py`](Visualisation.py) | The 3D tank view in PyVista: fish coloured by speed, the floor shaded by the light, and three sliders that change the radii while the simulation runs. `python Visualisation.py` opens it (needs `pyvista` and `vtk`). |
| [`checks/`](checks/README.md) | The 21 hand-built cases, adapted to the model with light. |
| [`experiments/`](experiments/README.md) | Pilots, the number of runs, the 420 final runs, the statistics and the reproducibility checks. |

## The design

| | |
|---|---|
| Light field | Horizontal stripes: light 1 up to a height of 4 BL, 0.4 from 8 to 12 BL, 0 from 16 BL, linear in between |
| Speed | 0.2 BL/s in the dark to 1.0 BL/s in full light: `speed = 0.2 + light × 0.8` |
| Condition A | The school: all three interactions, radii 0.5 / 3.0 / 5.5 BL |
| Condition B | Solitary fish: the same speed rule, no interactions (the control of Berdahl et al. 2013) |
| 12 more conditions | One radius shortened, the other two at baseline: repulsion 0.4, 0.3, 0.2, 0.1 BL; orientation 2.5, 2.0, 1.5, 1.0 BL; attraction 5.0, 4.0, 3.5, 3.0 BL |
| Runs | 30 per condition (420 in total), 6000 steps each (750 s), a different seed for every run |
| Outcome | Mean light at the fish positions in the last third of the run. Lower is darker |
| Successful run | Outcome more than 2 SD below the mean of the solitary fish (below 0.197) |
| The school "works" | Together, no collisions and ordered, with the thresholds fixed in stage 1 |

## The results

| Condition | Brightness, M (SD) | d against A | p | Successful | Works |
|---|---|---:|---:|---:|---:|
| **A: full school** | 0.098 (0.045) | – | – | 97 % | 100 % |
| **B: solitary fish** | 0.261 (0.032) | 4.18 | < .001 | 3 % | 0 % |
| Repulsion 0.4 BL | 0.156 (0.048) | 1.25 | < .001 | 87 % | 100 % |
| Repulsion 0.3 BL | 0.214 (0.074) | 1.90 | < .001 | 43 % | 100 % |
| Repulsion 0.2 BL | 0.217 (0.067) | 2.09 | < .001 | 40 % | 0 % |
| Repulsion 0.1 BL | 0.251 (0.070) | 2.61 | < .001 | 30 % | 0 % |
| Orientation 2.5 BL | 0.034 (0.040) | −1.50 | < .001 | 97 % | 97 % |
| Orientation 2.0 BL | 0.047 (0.079) | −0.79 | .046 | 97 % | 77 % |
| Orientation 1.5 BL | 0.201 (0.187) | 0.76 | .068 | 57 % | 0 % |
| Orientation 1.0 BL | 0.329 (0.105) | 2.88 | < .001 | 17 % | 0 % |
| Attraction 5.0 BL | 0.092 (0.055) | −0.11 | 1 | 93 % | 100 % |
| Attraction 4.0 BL | 0.100 (0.053) | 0.06 | 1 | 93 % | 97 % |
| Attraction 3.5 BL | 0.169 (0.053) | 1.45 | < .001 | 73 % | 100 % |
| Attraction 3.0 BL | 0.235 (0.065) | 2.46 | < .001 | 37 % | 100 % |

*d*: Cohen's d (positive = brighter than A). *p*: Welch's t-test against A, multiplied by 12 (Bonferroni); for B the uncorrected test of H1, t(52.3) = −16.2.

![Brightness of every run when one radius is shortened](experiments/fig_results.png)

*Every dot is one run. The black bar is the mean of the condition, and the dashed line is the mean of the solitary fish. The rightmost point of each panel is the full school.*

## Run it again

```
cd 3_final_experiment/experiments
python analysis.py          # the statistics and the figure from results.csv (seconds)
python check_runs.py        # six final runs again, compared with results.csv (a few minutes)
python run_experiment.py    # all 420 runs (about 1.5 hours; it continues where it stopped)
```

`analysis.py` gives the table above exactly. A run is fully set by its seed on one computer. On another computer the solitary runs repeat exactly, while single school runs can differ a little, because tiny rounding differences grow in a group of interacting fish; the condition means still agree. We checked this on a second computer: 8 new runs of five conditions gave means that agree with `results.csv` (Welch's test, p from .12 to .80).
