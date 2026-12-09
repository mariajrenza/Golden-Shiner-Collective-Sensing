"""Run the light experiments, measure them and summarise them.

The protocol, the thresholds and the verdict rules in this file were fixed BEFORE any light
experiment was run (the light phase plan, and checks/README.md, "Final Decision for Next Steps
with Light Implementation"). Do not change them after seeing results.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from light_model import DECISION_INTERVAL, DarkSpot, WallGradient, build_light_model
from study_tools import (
    COLLISION_TIME, PUCKETT_SETTINGS, TOGETHER_FRACTION, TOGETHER_TIME, change_settings, load_results,
)


# ---------------------------------------------------------------------------
# The protocol of every run (fixed before running)
# ---------------------------------------------------------------------------

# Puckett's model (study_tools.PUCKETT_SETTINGS) with the group starting together,
# as in trials seven and eight (checks/README.md, "Final Decision", point 7).
LIGHT_SETTINGS = change_settings(PUCKETT_SETTINGS, "A4, compact start", {"initial_spread": 0.25})

SEEDS = list(range(10))     # seeds 0 to 9, as in every trial
WARM_UP_SECONDS = 60        # light off (1 BL/s), so the group is assembled and moving
LIGHT_SECONDS = 300         # then the light is on: the "light period"
STEADY_SECONDS = 150        # the "steady window" = the last 150 s of the light period
DARK_HALF = 0.5             # time_to_dark_s: until at least half of the fish are in the darkest 10 %

FIELD_NAMES = ["WallGradient", "DarkSpot"]
GROUP = "group"             # the full social model
SOLITARY = "solitary"       # no social rules: the control of Berdahl et al. (2013)
GROUP_SIZE = 20             # the model we take to the light phase (checks/README.md)
GROUP_SIZES = [2, 5, 10, 20, 30]    # experiment 3; at most 30 because of crowding (checks/README.md, chapter 7)
SMALLEST_GROUP = 2          # experiment 3 compares 20 fish with 2 fish
SIZE_FIELD = "DarkSpot"     # experiment 3 uses the field whose dark part is away from the walls
OPTIONS_WITH_PUCKETT_RANGE = ["A", "B", "C"]
NARROW = "narrow"


# ---------------------------------------------------------------------------
# The verdict rules (fixed before running)
# ---------------------------------------------------------------------------

# Experiment 1 (checks/README.md, "Final Decision", point 4): C is the main option if, with A,
# the fish are faster than 1.6 BL/s more than 10 % of the time in at least one field.
FAST_TIME_LIMIT = 0.10

# Experiments 2 to 4: a difference counts as clear when it is larger than 2 standard errors.
STANDARD_ERRORS = 2

CLEAR_EFFECT = "clear collective effect"
WEAK_EFFECT = "weak effect"
NO_EFFECT = "no collective effect"
SIZE_EFFECT = "improves with group size"
NO_SIZE_EFFECT = "no clear size effect"

# Where the results are saved. Set RERUN = True to simulate again even when saved files exist.
DATA_FOLDER = Path(__file__).resolve().parent / "data"
RUNS_FOLDER = DATA_FOLDER / "runs"
RERUN = False


# ---------------------------------------------------------------------------
# Running one simulation
# ---------------------------------------------------------------------------

def make_field(field_name):
    """A new light field from its name."""
    if field_name == "WallGradient":
        return WallGradient()
    if field_name == "DarkSpot":
        return DarkSpot()
    raise ValueError(f"Unknown light field: {field_name}")


def seconds_to_steps(seconds):
    """Number of model steps in `seconds` (one step = 0.125 s)."""
    return round(seconds / DECISION_INTERVAL)


def make_configuration(field_name, option, condition, n_fish):
    """One configuration: the light field, the option, group or solitary, and the number of fish."""
    return {"field": field_name, "option": option, "condition": condition, "n_fish": n_fish}


def run_one(configuration, seed):
    """Warm-up with the light off, then the light on. Returns the finished model and the runtime (s)."""
    start_time = time.perf_counter()
    settings = change_settings(LIGHT_SETTINGS, "light run", {"n_fish": configuration["n_fish"]})
    social = configuration["condition"] == GROUP
    field = make_field(configuration["field"])
    model = build_light_model(settings, seed, field, configuration["option"], social)

    # Warm-up: the light is off and every fish swims at 1 BL/s.
    for _ in range(seconds_to_steps(WARM_UP_SECONDS)):
        model.step()

    # The light period.
    model.switch_light_on()
    for _ in range(seconds_to_steps(LIGHT_SECONDS)):
        model.step()

    runtime = time.perf_counter() - start_time
    return model, runtime


def add_configuration_columns(table, configuration, seed):
    """Put the configuration and the seed in the first columns of a table."""
    table.insert(0, "seed", seed)
    table.insert(0, "n_fish", configuration["n_fish"])
    table.insert(0, "condition", configuration["condition"])
    table.insert(0, "option", configuration["option"])
    table.insert(0, "field", configuration["field"])
    return table


def model_records(model, configuration, seed):
    """The model-level DataCollector table of one run (one row per recorded second)."""
    records = model.datacollector.get_model_vars_dataframe().reset_index(drop=True)
    return add_configuration_columns(records, configuration, seed)


def agent_records(model, configuration, seed):
    """The agent-level DataCollector table of one run (one row per fish per recorded second)."""
    agents = model.datacollector.get_agent_vars_dataframe().reset_index()
    agents["time_s"] = agents["Step"] * DECISION_INTERVAL
    agents = agents[["time_s", "AgentID", "x", "y", "speed", "light"]]
    return add_configuration_columns(agents, configuration, seed)


# ---------------------------------------------------------------------------
# Summarising one simulation
# ---------------------------------------------------------------------------

def light_period(records):
    """The records of the light period (the 300 s after the light is switched on)."""
    return records[records["time_s"] > WARM_UP_SECONDS]


def steady_window(records):
    """The records of the last 150 s of the light period."""
    start = WARM_UP_SECONDS + LIGHT_SECONDS - STEADY_SECONDS
    return records[records["time_s"] > start]


def time_to_dark(records):
    """Seconds from light on until at least half of the fish are in the darkest 10 % (NaN = never)."""
    from_light_on = records[records["time_s"] >= WARM_UP_SECONDS]
    for index in range(len(from_light_on)):
        row = from_light_on.iloc[index]
        if row["fraction_in_darkest_tenth"] >= DARK_HALF:
            return row["time_s"] - WARM_UP_SECONDS
    return np.nan


def summarise_run(records, configuration, seed, area_average, runtime):
    """One row of results for one run."""
    light = light_period(records)
    steady = steady_window(records)
    at_light_on = records[records["time_s"] == WARM_UP_SECONDS]
    together = light["largest_fraction"] >= TOGETHER_FRACTION

    return {
        "field": configuration["field"],
        "option": configuration["option"],
        "condition": configuration["condition"],
        "n_fish": configuration["n_fish"],
        "seed": seed,
        "mean_light_at_light_on": float(at_light_on["mean_light"].iloc[0]),
        "steady_mean_light": float(steady["mean_light"].mean()),
        "area_average_light": area_average,
        "time_to_dark_s": time_to_dark(records),
        "fraction_fast": float(light["fraction_fast"].mean()),
        "collision_fraction": float(light["collision"].mean()),
        "together_fraction": float(together.mean()),
        "mean_polarization": float(light["polarization"].mean()),
        "mean_decisions_per_second": float(light["decisions_per_second"].mean()),
        "runtime_s": runtime,
    }


# ---------------------------------------------------------------------------
# Running (or loading) many simulations
# ---------------------------------------------------------------------------

def configuration_name(configuration):
    """A file name for a configuration, for example "DarkSpot_C_group_20fish"."""
    return (f"{configuration['field']}_{configuration['option']}_"
            f"{configuration['condition']}_{configuration['n_fish']}fish")


def saved_file_paths(configuration):
    """Where the summaries, model records and fish records of one configuration are saved."""
    name = configuration_name(configuration)
    summary_path = RUNS_FOLDER / (name + "_summary.csv")
    records_path = RUNS_FOLDER / (name + "_records.csv.gz")
    agents_path = RUNS_FOLDER / (name + "_agents.csv.gz")
    return summary_path, records_path, agents_path


def is_saved(configuration, save_agents):
    """True when the saved files of this configuration exist (and the fish records, if needed)."""
    summary_path, records_path, agents_path = saved_file_paths(configuration)
    if not summary_path.exists() or not records_path.exists():
        return False
    if save_agents and not agents_path.exists():
        return False
    return True


def run_configuration(configuration, save_agents=False):
    """Run the 10 seeds of one configuration and save them, or load them if they are saved.

    Returns (summaries, records). A configuration that appears in two experiments is
    therefore run only once. Fish records are only saved when save_agents is True.
    """
    summary_path, records_path, agents_path = saved_file_paths(configuration)
    if is_saved(configuration, save_agents) and not RERUN:
        return load_results(summary_path), load_results(records_path)

    summary_rows = []
    record_tables = []
    agent_tables = []
    for seed in SEEDS:
        model, runtime = run_one(configuration, seed)
        records = model_records(model, configuration, seed)
        summary_rows.append(summarise_run(records, configuration, seed, model.area_average_light, runtime))
        record_tables.append(records)
        if save_agents:
            agent_tables.append(agent_records(model, configuration, seed))

    RUNS_FOLDER.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.concat(record_tables, ignore_index=True).to_csv(records_path, index=False)
    if save_agents:
        pd.concat(agent_tables, ignore_index=True).to_csv(agents_path, index=False)

    total_seconds = 0.0
    for row in summary_rows:
        total_seconds += row["runtime_s"]
    print(f"{configuration_name(configuration)}: {len(SEEDS)} runs in {total_seconds / 60:.1f} min", flush=True)
    # Return the saved files, so a fresh run and a later reload give exactly the same numbers.
    return load_results(summary_path), load_results(records_path)


def run_experiment(experiment_number, configurations, save_agents=False):
    """Run (or load) every configuration of one experiment. Returns (summaries, records)."""
    summary_tables = []
    record_tables = []
    for configuration in configurations:
        summaries, records = run_configuration(configuration, save_agents)
        summary_tables.append(summaries)
        record_tables.append(records)
    summaries = pd.concat(summary_tables, ignore_index=True)
    summaries.insert(0, "experiment", experiment_number)
    records = pd.concat(record_tables, ignore_index=True)
    return summaries, records


def load_agent_records(configuration):
    """The saved fish records of one configuration (only saved for experiment 2)."""
    _, _, agents_path = saved_file_paths(configuration)
    return load_results(agents_path)


# ---------------------------------------------------------------------------
# The four experiments (fixed before running)
# ---------------------------------------------------------------------------

def experiment_1_configurations():
    """Experiment 1: option A, groups of 20, both fields."""
    configurations = []
    for field_name in FIELD_NAMES:
        configurations.append(make_configuration(field_name, "A", GROUP, GROUP_SIZE))
    return configurations


def experiment_2_configurations(main_option):
    """Experiment 2: the main option, groups of 20 and 20 solitary fish, both fields."""
    configurations = []
    for field_name in FIELD_NAMES:
        for condition in [GROUP, SOLITARY]:
            configurations.append(make_configuration(field_name, main_option, condition, GROUP_SIZE))
    return configurations


def experiment_3_configurations(main_option):
    """Experiment 3: the main option, DarkSpot, groups of 2, 5, 10, 20 and 30 fish."""
    configurations = []
    for n_fish in GROUP_SIZES:
        configurations.append(make_configuration(SIZE_FIELD, main_option, GROUP, n_fish))
    return configurations


def robustness_options(main_option):
    """Experiment 4: the two options of A, B and C that are not the main one, plus "narrow"."""
    options = []
    for option in OPTIONS_WITH_PUCKETT_RANGE:
        if option != main_option:
            options.append(option)
    options.append(NARROW)
    return options


def experiment_4_configurations(main_option):
    """Experiment 4: each robustness option, groups of 20 and 20 solitary fish, both fields."""
    configurations = []
    for option in robustness_options(main_option):
        for field_name in FIELD_NAMES:
            for condition in [GROUP, SOLITARY]:
                configurations.append(make_configuration(field_name, option, condition, GROUP_SIZE))
    return configurations


# ---------------------------------------------------------------------------
# Verdicts (fixed before running)
# ---------------------------------------------------------------------------

def mean_and_standard_error(values):
    """Mean and standard error (over seeds) of a list of numbers."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    standard_error = values.std(ddof=1) / np.sqrt(len(values))
    return mean, standard_error


def select_runs(summaries, field_name, option, condition, n_fish=GROUP_SIZE):
    """The summary rows of one configuration."""
    chosen = ((summaries["field"] == field_name) & (summaries["option"] == option)
              & (summaries["condition"] == condition) & (summaries["n_fish"] == n_fish))
    return summaries[chosen]


def fast_fraction_per_field(summaries):
    """Experiment 1: fraction of fish-time faster than 1.6 BL/s during the light period, per field.

    Every run has the same number of fish and records, so the mean over the seeds is the
    fraction of all fish-time pooled over the seeds.
    """
    fractions = {}
    for field_name in FIELD_NAMES:
        runs = summaries[summaries["field"] == field_name]
        fractions[field_name] = float(runs["fraction_fast"].mean())
    return fractions


def choose_main_option(fast_fractions):
    """Experiment 1 rule, applied literally: C if above 10 % in at least one field, otherwise A."""
    for field_name in fast_fractions:
        if fast_fractions[field_name] > FAST_TIME_LIMIT:
            return "C"
    return "A"


def compare_group_and_solitary(summaries, field_name, option):
    """Experiment 2 verdict, with steady_mean_light (lower = darker = better)."""
    group = select_runs(summaries, field_name, option, GROUP)["steady_mean_light"]
    solitary = select_runs(summaries, field_name, option, SOLITARY)["steady_mean_light"]
    group_mean, group_se = mean_and_standard_error(group)
    solitary_mean, solitary_se = mean_and_standard_error(solitary)

    # The difference is positive when the groups are in darker water than the solitary fish.
    difference = solitary_mean - group_mean
    difference_se = np.sqrt(group_se ** 2 + solitary_se ** 2)

    if group_mean < solitary_mean and difference > STANDARD_ERRORS * difference_se:
        verdict = CLEAR_EFFECT
    elif group_mean < solitary_mean:
        verdict = WEAK_EFFECT
    else:
        verdict = NO_EFFECT

    return {
        "field": field_name, "option": option,
        "group_mean": group_mean, "group_se": group_se,
        "solitary_mean": solitary_mean, "solitary_se": solitary_se,
        "difference": difference, "difference_se": difference_se,
        "n_seeds_group": len(group), "n_seeds_solitary": len(solitary),
        "verdict": verdict,
    }


def compare_group_sizes(summaries, option):
    """Experiment 3 verdict: is steady_mean_light at 20 fish lower than at 2 fish by more than 2 SE?"""
    large = select_runs(summaries, SIZE_FIELD, option, GROUP, GROUP_SIZE)["steady_mean_light"]
    small = select_runs(summaries, SIZE_FIELD, option, GROUP, SMALLEST_GROUP)["steady_mean_light"]
    large_mean, large_se = mean_and_standard_error(large)
    small_mean, small_se = mean_and_standard_error(small)

    # The difference is positive when 20 fish are in darker water than 2 fish.
    difference = small_mean - large_mean
    difference_se = np.sqrt(large_se ** 2 + small_se ** 2)

    if large_mean < small_mean and difference > STANDARD_ERRORS * difference_se:
        verdict = SIZE_EFFECT
    else:
        verdict = NO_SIZE_EFFECT

    return {
        "option": option,
        "mean_20_fish": large_mean, "se_20_fish": large_se,
        "mean_2_fish": small_mean, "se_2_fish": small_se,
        "difference": difference, "difference_se": difference_se,
        "n_seeds": len(large),
        "verdict": verdict,
    }


def side_effects(summaries):
    """Collisions and time together during the light period, per configuration, with flags.

    A flag marks the artefacts of checks/README.md, chapter 8: collisions in more than 5 % of the
    time (study_tools.COLLISION_TIME) or the group together in less than 90 % of the time
    (study_tools.TOGETHER_TIME). Solitary fish have no social rules, so for them both numbers
    describe independent fish, not a group.
    """
    rows = []
    configurations = summaries[["field", "option", "condition", "n_fish"]].drop_duplicates()
    for index in range(len(configurations)):
        configuration = configurations.iloc[index]
        runs = select_runs(summaries, configuration["field"], configuration["option"],
                           configuration["condition"], configuration["n_fish"])
        collision_mean, collision_se = mean_and_standard_error(runs["collision_fraction"])
        together_mean, together_se = mean_and_standard_error(runs["together_fraction"])

        flags = []
        if collision_mean > COLLISION_TIME:
            flags.append("collisions > 5 %")
        if together_mean < TOGETHER_TIME:
            flags.append("together < 90 %")

        rows.append({
            "field": configuration["field"], "option": configuration["option"],
            "condition": configuration["condition"], "n_fish": configuration["n_fish"],
            "collision_mean": collision_mean, "collision_se": collision_se,
            "together_mean": together_mean, "together_se": together_se,
            "n_seeds": len(runs),
            "flag": ", ".join(flags),
        })
    return pd.DataFrame(rows)


def mean_and_error_text(mean, standard_error, decimals=3):
    """A text like "0.412 ± 0.015" (mean ± standard error)."""
    return f"{mean:.{decimals}f} ± {standard_error:.{decimals}f}"
