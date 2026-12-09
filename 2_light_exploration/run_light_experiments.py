"""Run all light experiments and save the results in data/runs/ (about 10 minutes).

The notebook light_phase.ipynb calls exactly the same functions: when the saved files exist,
it only loads them. Run from the repository root with:
    python 2_light_exploration/run_light_experiments.py
"""

from pathlib import Path
import sys
import time

# Let Python find light_tools.py next to this file.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import light_tools

start_time = time.perf_counter()

# Experiment 1: the speed check with option A, and the choice of the main option.
summaries_1, records_1 = light_tools.run_experiment(1, light_tools.experiment_1_configurations())
fast_fractions = light_tools.fast_fraction_per_field(summaries_1)
main_option = light_tools.choose_main_option(fast_fractions)
print("Experiment 1: fraction of fish-time faster than 1.6 BL/s:", fast_fractions, "-> main option", main_option)

# Experiment 2 also saves the fish positions (for the heatmaps). Then experiments 3 and 4.
light_tools.run_experiment(2, light_tools.experiment_2_configurations(main_option), save_agents=True)
light_tools.run_experiment(3, light_tools.experiment_3_configurations(main_option))
light_tools.run_experiment(4, light_tools.experiment_4_configurations(main_option))

minutes = (time.perf_counter() - start_time) / 60
print(f"All experiments finished in {minutes:.1f} min.")
