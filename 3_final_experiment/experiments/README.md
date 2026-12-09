# Experiments for the report

These files run the experiments and the analysis of the report. They use the model `../shiner_model.py` and the helper
functions in `study_tools.py` (the same study code as in `../../1_school_model/checks/study_code/`) without changing them.
Run all commands from this folder (`experiments/`). You need the packages in `../../requirements.txt`.

## Files

| File | What it does |
|---|---|
| `simulation.py` | One run of the model (`run_one`) and the measures: brightness, together, collisions, ordered, works |
| `run_pilot.py` | Pilot to decide the number of runs: conditions A, B and orientation radius 1.5 BL, 30 runs each (seeds 1-30) -> `pilot4.csv` |
| `number_of_runs.py` | Coefficient of variation against number of runs, and power analysis (uses `pilot4.csv`) -> `fig_cv.png` |
| `run_experiment.py` | Final experiment: 14 conditions x 30 runs (seeds 1000-2329), about 1.5 hours -> `results.csv` |
| `analysis.py` | t-tests, Cohen's d, Bonferroni, success rates, figure (uses `results.csv`) -> `results_table.csv`, `fig_results.png` |
| `check_runs.py`, `check_means.py` | Checks that the results can be reproduced (see below) |
| `results.csv` | The 420 final runs, one row per run. `outcome` is the average brightness in the last third of a run |
| `exploratory_pilots/` | Results of the first, exploratory pilots (speed range, run length, radius levels). They used other settings; their seeds (1-30) are not used in the final experiment |

## Conditions
A = school with all three interactions; B = solitary fish (no interactions); rep / ori / att = one radius shortened (repulsion 0.4-0.1, orientation 2.5-1.0, attraction 5.0-3.0 BL), the other two stay at baseline. Speed range 0.2-1.0 BL/s, 6000 steps per run.

## Running everything
1. `python run_pilot.py` (about 10 minutes), then `python number_of_runs.py`
2. `python run_experiment.py` (about 1.5 hours; it saves after every run, so if it stops you can start it again and it continues)
3. `python analysis.py`

Every run starts a new process, because the model keeps some memory between runs and a long loop in one process can run out of memory. `run_experiment.py` uses two processes at the same time (`workers`); change this number to fit your computer.

## Reproducing the results
Each run is fully determined by its seed, so running the same seed again on the same computer with the same package versions gives the same number.
- `python check_runs.py` (1 minute) runs six final runs again and compares them with `results.csv`. On another computer, single runs can differ a little, because tiny rounding differences grow in a school of interacting fish.
- `python check_means.py` (about 10 minutes) runs eight new runs of five conditions and compares their means with `results.csv`. The means should agree even if single runs differ.
