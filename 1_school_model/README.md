# 1. The school before the light

Before a school can find the dark, it has to be a school. This folder holds the fish model without light and everything we did to understand it: seven model checks and eight trials. The full story, with every number and decision, is in **[`checks/README.md`](checks/README.md)**.

## What is here

| File or folder | What it is |
|---|---|
| [`shiner_model.py`](shiner_model.py) | The school model (Mesa): three zones, repulsion first, all fish decide at the same time. This is the file exactly as the checks used it, before light was added. |
| [`checks/README.md`](checks/README.md) | **Start here.** Eight chapters: what we asked, what we did, what we found and what we decided. |
| [`checks/model_checks/`](checks/model_checks/) | Checks 01 to 07: the rules with hand-built cases, the recording, the metrics, 10 random starts, the decision rate. |
| [`checks/trial_one/`](checks/trial_one/), [`trial_two/`](checks/trial_two/), [`trial_three/`](checks/trial_three/) | Why some groups looked broken, and why the results changed with the time step. |
| [`checks/study_code/`](checks/study_code/) | A study version of the model (turn limit and noise per decision, optional extras), the fixed definition of "the school works", and 10 tests. |
| `checks/trial_four_…` to `trial_eight_…` | Paper parameters, choices the papers do not discuss, step length, the minimum model and crowding, speed pulses. |
| [`Golden_Shiner_MAS_Complete.ipynb`](Golden_Shiner_MAS_Complete.ipynb) | The first complete notebook of the project: model, DataCollector, quick plots, a first 3D view, and how the code grew. |
| [`past_repo/`](past_repo/README.md) | Early prototypes kept for reference (one fish, neighbour detection, first repulsion and attraction). Not used by anything else. |

## How to run it

```
python -m pip install -r requirements.txt                 # from the repository root (Python 3.11)
python 1_school_model/checks/study_code/test_study_model.py    # 10 tests, about 10 seconds
```

The notebooks find `shiner_model.py` by walking up from their own folder, so they can be opened from anywhere inside `1_school_model/`. Every trial loads its saved results from its `data/` folder. Trials one to three are an archive: they are slow and they compare fingerprints of their code, so read them rather than re-run them.

## What we learned here, in five lines

1. The three rules work: polarization 0.87 with all rules against 0.22 without social rules.
2. Groups that looked broken were still assembling. All 30 random starts came together within 180 s.
3. The time step is the reaction time of the fish (0.125 s), not a number to make smaller.
4. Only the **step length** (speed × time step) matters. The school works up to 0.125 BL per decision; above that, fish start to collide.
5. **Crowding** explains the sensitive parameters: a group about r_o wide holds about 0.9 × (r_o / r_r)² fish, 33 for our radii.

These five points decided how light was added: see [`../2_light_exploration/`](../2_light_exploration/) and [`../3_final_experiment/`](../3_final_experiment/).
