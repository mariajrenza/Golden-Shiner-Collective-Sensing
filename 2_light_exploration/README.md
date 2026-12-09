# 2. Light exploration: two light fields and three ways to handle fast fish

This folder is a **side study**. It was made after the trials of [`../1_school_model/`](../1_school_model/) and before the final experiment of the group, to carry out the plan at the end of [`checks/README.md`](../1_school_model/checks/README.md#final-decision-for-next-steps-with-light-implementation). It is **not** part of the final experiment or of the report ([`../3_final_experiment/`](../3_final_experiment/) is). We keep it because it asks the same question in a different way, and because its main lesson shows up again in the final experiment: the collective effect needs a strong difference in speed between bright and dark water.

Golden shiners swim faster in bright light and slower in the dark. Because they stay together, a school can drift into dark water even though no single fish knows where the dark is (Berdahl et al. 2013). Here we add that light-dependent speed to the validated school model and test, with rules fixed before running, whether groups find the dark better than solitary fish.

## What is here

| File | What it does |
|---|---|
| [`light_phase.ipynb`](light_phase.ipynb) | **The notebook.** Everything from start to end, with its saved outputs: the model without light, the light, the tests, the four experiments, the figures and the verdicts. |
| [`light_model.py`](light_model.py) | The light fields (WallGradient, DarkSpot, Uniform), the speed rule, the options A/B/C/narrow, `LightFish`, `LightModel` (with a Mesa DataCollector) and `build_light_model`. It builds on [`../1_school_model/checks/study_code/`](../1_school_model/checks/study_code/); the school model [`../1_school_model/shiner_model.py`](../1_school_model/shiner_model.py) is only imported. |
| [`light_tools.py`](light_tools.py) | Running one experiment, measuring it and summarising it. **All protocols, thresholds and verdict rules are fixed here.** |
| [`test_light_model.py`](test_light_model.py) | Eight tests with plain asserts. |
| [`run_light_experiments.py`](run_light_experiments.py) | Runs all experiments with the same functions and saves the results in `data/runs/` (200 runs, about 10 minutes). |
| [`data/all_summaries.csv`](data/all_summaries.csv), [`data/report_table.csv`](data/report_table.csv) | One summary row per run, and the table below. |
| [`figures/`](figures/) | The six figures. |

The raw runs (`data/runs/`, 14 MB: one record per second for every run, and the fish positions of experiment 2) are not in the repository. The script above creates them again.

## How to run it

1. Python 3.11 with `python -m pip install -r requirements.txt` (from the repository root).
2. Tests: `python 2_light_exploration/test_light_model.py` (8 tests, a few seconds).
3. Experiments: `python 2_light_exploration/run_light_experiments.py` (about 10 minutes).
4. Then open `light_phase.ipynb` and choose *Restart Kernel → Run All*. It loads the saved runs.

## The protocol (fixed before running)

- Puckett's model (`study_tools.PUCKETT_SETTINGS`: 20 fish, zones 0.5 / 3 / 5.5 BL, 270°, turn 1.75 rad and noise 0.01 rad per decision, 28 × 28 BL arena, dt = 0.125 s), with the group starting together. Seeds 0 to 9.
- 60 s warm-up with the light off (1 BL/s), then 300 s with the light on. The **steady window** is the last 150 s.
- Speed = 0.2 + light × 4.8 BL/s (light from 0 = dark to 1 = bright, read by each fish at its own position when it decides).
- **WallGradient:** light 1 at the bottom wall, 0 at the top wall. **DarkSpot:** light = min(1, d / 7), dark in the middle, away from the walls.
- **A:** Puckett as it is. **B:** never faster than 1.6 BL/s. **C:** a fish decides every 0.125 s, or earlier, so that it never swims more than 0.125 BL between two decisions (up to 40 decisions per second). **narrow:** like A with 0.5 to 1.0 BL/s, the range of the first light draft.
- **Solitary fish:** the same model without social rules (the control of Berdahl et al. 2013).
- A difference is **clear** when it is larger than 2 standard errors (SE over 10 seeds).

## The main option (experiment 1)

With option A the fish swim faster than 1.6 BL/s during **10.7 %** of the fish-time in WallGradient and **84.1 %** in DarkSpot. The rule of [`checks/README.md`](../1_school_model/checks/README.md#final-decision-for-next-steps-with-light-implementation) (point 4) says: above 10 % in at least one field → **C is the main option**. A, B and narrow are robustness checks.

## What came out

| Question | Verdict | Numbers (steady mean light, mean ± SE, 10 seeds each) | Figure |
|---|---|---|---|
| Collective effect, WallGradient (C) | **clear collective effect** | groups 0.122 ± 0.014 vs solitary 0.270 ± 0.004 (10.3 SE); area average 0.500 | light_over_time, heatmaps |
| Collective effect, DarkSpot (C) | **clear collective effect** | groups 0.376 ± 0.036 vs solitary 0.856 ± 0.002 (13.3 SE); area average 0.935 | light_over_time, heatmaps |
| Group size, DarkSpot (C) | **improves with group size** (exploratory) | 20 fish 0.376 ± 0.036 vs 2 fish 0.897 ± 0.016 (13.3 SE); but 5 fish 0.974, 10 fish 0.918, 30 fish 0.236: a jump between 10 and 20 that we did not test further | group_size |
| Robustness (A, B, narrow) | **WallGradient: holds in 2 of 3; DarkSpot: holds in 1 of 3** | WallGradient: A clear (10.3 SE), B clear (4.3 SE), narrow none (−0.2 SE). DarkSpot: A clear (8.2 SE), B none (−3.3 SE), narrow none (−5.7 SE) | robustness |
| Artefacts (groups) | **1 of 12 group configurations flagged** | DarkSpot with A: a collision in 32 % of the time, together only 83 % of the time. C: no collisions | side_effects |

**In short.**

- **The effect:** with C, groups of 20 find the dark much better than solitary fish in both fields. In DarkSpot, where walls cannot help, all 10 groups reach the dark spot, while solitary fish end only a little darker than a random place.
- **Its conditions:** the effect needs a large speed contrast (it disappears with narrow, and with B in DarkSpot) and a large enough group (2 to 10 fish do no better than solitary fish).
- **Not a finding:** solitary fish also find darker water than a random place. That is kinesis (more time where they are slow), and it matches the 1 / speed prediction to within 0.012.
- **Surprises:** small, very polarized groups stay near the bright walls in DarkSpot. C, chosen by the rule, is the only option that finds the dark spot without collisions, but C also changes how often a fish decides.

## How it connects to the final experiment

- The group's pilots found the same condition on their own: with speeds of 0.5 to 1.0 BL/s a school was no darker than solitary fish (0.389 against 0.377, 30 runs each), and with 0.2 to 1.0 BL/s it was much darker ([`../3_final_experiment/experiments/exploratory_pilots/`](../3_final_experiment/experiments/exploratory_pilots/)). Here the narrow range gives the same answer.
- The final experiment does not need the options A, B and C: it limits the speed to 1 BL/s, so a fish never swims more than 0.125 BL between two decisions. That is the same limit that option C enforces.
- Things tested here and not in the final experiment are open questions there: a dark region away from the walls, other group sizes, 270° vision, the turn limit and noise.

## Figures

| | |
|---|---|
| ![fields](figures/fields.png) | ![light over time](figures/light_over_time.png) |
| 1. The two light fields and their darkest 10 % | 2. Mean light at the fish, groups vs solitary (option C) |
| ![heatmaps](figures/heatmaps.png) | ![group size](figures/group_size.png) |
| 3. Where the fish spend the steady window | 4. Steady mean light against group size (DarkSpot) |
| ![robustness](figures/robustness.png) | ![side effects](figures/side_effects.png) |
| 5. Every option, groups vs solitary | 6. Collisions and time together (groups of 20) |

## Limitations

Fish are points; 10 seeds per configuration; the thresholds are project choices; the light fields do not move; with C light changes both speed and decision rate; records are taken once per second; the group-size result was not followed up; and the limitations of [`checks/README.md`](../1_school_model/checks/README.md#limitations). Details are in section 9 of the notebook.

References are in the [main README](../README.md#references).
