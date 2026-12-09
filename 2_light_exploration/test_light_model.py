"""Tests for light_model.py.

Run from any folder with:
    python light/test_light_model.py
Every test uses plain asserts and prints one line when it passes.
"""

from pathlib import Path
import sys

import numpy as np

# Let Python find light_model.py next to this file (it then finds the study code itself).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_model import (
    ARENA_SIZE, MAX_STEP_LENGTH, SAFE_SPEED_LIMIT, DarkSpot, Uniform, WallGradient,
    area_average_light, build_light_model, darkest_tenth_threshold,
)
from light_tools import LIGHT_SETTINGS
from study_tools import PUCKETT_SETTINGS, build_model, change_settings, fish_headings, fish_positions

# The columns the DataCollector must have (part 1d of the light phase plan).
MODEL_COLUMNS = [
    "time_s", "light_on", "mean_light", "fraction_fast", "fraction_in_darkest_tenth",
    "polarization", "rotation", "largest_fraction", "closest_pair", "collision",
    "centroid_x", "centroid_y", "decisions_per_second",
]
AGENT_COLUMNS = ["x", "y", "speed", "light"]


def fish_speeds(model):
    """Speeds of all fish, ordered by fish ID."""
    fish_by_id = sorted(model.agents, key=lambda fish: fish.unique_id)
    speeds = []
    for fish in fish_by_id:
        speeds.append(fish.speed)
    return np.array(speeds)


def test_light_off_matches_study_model():
    """1. Light off: options A, B and narrow give EXACTLY the same fish as StudyModel (100 steps)."""
    for settings in [PUCKETT_SETTINGS, LIGHT_SETTINGS]:
        for option in ["A", "B", "narrow"]:
            for seed in range(3):
                study = build_model(settings, seed)
                light = build_light_model(settings, seed, WallGradient(), option)
                for _ in range(100):
                    study.step()
                    light.step()
                assert np.array_equal(fish_positions(study), fish_positions(light)), (option, seed)
                assert np.array_equal(fish_headings(study), fish_headings(light)), (option, seed)
    print("Test 1 passed: light off, options A, B and narrow = StudyModel "
          "(Puckett settings with both starts, seeds 0-2, 100 steps, exact).")


def test_uniform_light_speed():
    """2. Uniform(0.5) light on, option A: after one step every fish swims 0.2 + 0.5 * 4.8 = 2.6 BL/s."""
    model = build_light_model(LIGHT_SETTINGS, 0, Uniform(0.5), "A")
    model.switch_light_on()
    model.step()
    speeds = fish_speeds(model)
    assert np.allclose(speeds, 2.6, rtol=0, atol=1e-12), speeds
    print("Test 2 passed: Uniform(0.5) light, option A -> every fish swims 2.6 BL/s.")


def test_option_b_speed_limit():
    """3. Option B never swims faster than 1.6 BL/s, even in full light."""
    model = build_light_model(LIGHT_SETTINGS, 0, Uniform(1.0), "B")
    model.switch_light_on()
    for _ in range(40):
        model.step()
        assert fish_speeds(model).max() <= SAFE_SPEED_LIMIT, "a fish of option B swam faster than 1.6 BL/s"
    assert np.allclose(fish_speeds(model), SAFE_SPEED_LIMIT, rtol=0, atol=1e-12)
    print("Test 3 passed: Uniform(1) light, option B -> every fish swims exactly 1.6 BL/s, never more.")


def test_option_c_light_off_matches_option_a():
    """4. Light off (1 BL/s): option C gives the same positions as option A after 8 steps.

    At 1 BL/s or slower both options make one decision every 0.125 s. C adds the same
    distance in five small parts, so we allow a tiny rounding difference.
    """
    for seed in range(5):
        model_a = build_light_model(LIGHT_SETTINGS, seed, WallGradient(), "A")
        model_c = build_light_model(LIGHT_SETTINGS, seed, WallGradient(), "C")
        for _ in range(8):
            model_a.step()
            model_c.step()
        assert np.allclose(fish_positions(model_a), fish_positions(model_c), rtol=0, atol=1e-9), seed
        assert np.allclose(fish_headings(model_a), fish_headings(model_c), rtol=0, atol=1e-9), seed
    print("Test 4 passed: light off, option C = option A after 8 steps (seeds 0-4, atol 1e-9).")


def longest_distance_between_decisions(model):
    """The longest distance (BL) any fish swam between two of its decisions."""
    longest = 0.0
    for fish in model.agents:
        longest = max(longest, fish.longest_distance_between_decisions)
    return longest


def test_option_c_decisions():
    """5. Option C: 40 decisions per second at 5 BL/s, and never more than 0.125 BL between two decisions."""
    # Uniform(1) light: every fish swims 5 BL/s.
    model = build_light_model(LIGHT_SETTINGS, 0, Uniform(1.0), "C")
    model.switch_light_on()
    for _ in range(24):     # 3 s
        model.step()
    records = model.datacollector.get_model_vars_dataframe()
    after_start = records[records["time_s"] > 0]
    assert np.allclose(after_start["decisions_per_second"], 40.0, rtol=0, atol=1e-12), after_start
    longest = longest_distance_between_decisions(model)
    assert longest <= MAX_STEP_LENGTH + 1e-9, longest
    assert longest > MAX_STEP_LENGTH - 1e-9, "at 5 BL/s every decision should come after exactly 0.125 BL"

    # WallGradient light: speeds from 0.2 to 5 BL/s, so the decision rate changes from fish to fish.
    model = build_light_model(LIGHT_SETTINGS, 0, WallGradient(), "C")
    model.switch_light_on()
    for _ in range(160):    # 20 s
        model.step()
    records = model.datacollector.get_model_vars_dataframe()
    after_start = records[records["time_s"] > 0]
    longest = longest_distance_between_decisions(model)
    assert longest <= MAX_STEP_LENGTH + 1e-9, longest
    assert after_start["decisions_per_second"].min() >= 8.0 - 1e-12
    assert after_start["decisions_per_second"].max() <= 40.0 + 1e-12
    print(f"Test 5 passed: option C, Uniform(1) -> 40 decisions per second; WallGradient -> "
          f"{after_start['decisions_per_second'].min():.1f} to {after_start['decisions_per_second'].max():.1f} "
          f"per second; longest distance between decisions {longest:.6f} BL (limit 0.125).")


def test_light_fields():
    """6. The light fields: values between 0 and 1, the right values at the edges, and the area average."""
    points = np.linspace(-5, ARENA_SIZE + 5, 301)       # also a little outside the arena
    x, y = np.meshgrid(points, points)
    for field in [WallGradient(), DarkSpot(), Uniform(0.3)]:
        light = field.brightness(x, y)
        assert light.min() >= 0 and light.max() <= 1, field.name

    wall = WallGradient()
    assert wall.brightness(3.0, 0.0) == 1.0 and wall.brightness(20.0, ARENA_SIZE) == 0.0

    spot = DarkSpot()
    assert spot.brightness(14.0, 14.0) == 0.0
    assert spot.brightness(14.0 + 7.0, 14.0) == 1.0 and spot.brightness(0.0, 0.0) == 1.0
    assert abs(spot.brightness(14.0, 14.0 + 3.5) - 0.5) < 1e-12

    assert round(area_average_light(wall, ARENA_SIZE), 3) == 0.5
    assert abs(darkest_tenth_threshold(wall, ARENA_SIZE) - 0.1) < 0.01
    print(f"Test 6 passed: fields between 0 and 1; area average WallGradient = "
          f"{area_average_light(wall, ARENA_SIZE):.3f}, DarkSpot = {area_average_light(spot, ARENA_SIZE):.3f}; "
          f"darkest 10 % below {darkest_tenth_threshold(wall, ARENA_SIZE):.3f} and "
          f"{darkest_tenth_threshold(spot, ARENA_SIZE):.3f}.")


def test_data_collector():
    """7. The DataCollector has one row per recorded second plus the initial state, with the right columns."""
    model = build_light_model(LIGHT_SETTINGS, 0, DarkSpot(), "A")
    for _ in range(3 * 8 + 5):      # 3 whole seconds and 5 steps more
        model.step()
    records = model.datacollector.get_model_vars_dataframe()
    assert list(records.columns) == MODEL_COLUMNS, list(records.columns)
    assert list(records["time_s"]) == [0.0, 1.0, 2.0, 3.0]
    agents = model.datacollector.get_agent_vars_dataframe()
    assert list(agents.columns) == AGENT_COLUMNS, list(agents.columns)
    assert len(agents) == 4 * LIGHT_SETTINGS["n_fish"]
    print("Test 7 passed: 4 records after 3.6 s (t = 0, 1, 2, 3 s) with the 13 model columns and 4 fish columns.")


def possible_headings_after_bounce(heading):
    """The old heading, and the old heading after a bounce off a side wall, a top wall or a corner."""
    return [
        heading,
        np.array([-heading[0], heading[1]]),
        np.array([heading[0], -heading[1]]),
        np.array([-heading[0], -heading[1]]),
    ]


def test_solitary_fish_swim_straight():
    """8. Solitary fish without noise swim in straight lines between wall bounces (light on)."""
    settings = change_settings(LIGHT_SETTINGS, "no noise", {"noise_per_decision": 0.0})
    bounces = 0
    for option in ["A", "C"]:
        model = build_light_model(settings, 0, WallGradient(), option, social=False)
        model.switch_light_on()
        for _ in range(800):        # 100 s
            old_headings = fish_headings(model)
            old_positions = fish_positions(model)
            model.step()
            new_headings = fish_headings(model)
            new_positions = fish_positions(model)
            speeds = fish_speeds(model)
            for fish in range(len(new_headings)):
                # The heading may only change by a bounce off a wall.
                matches = []
                for candidate in possible_headings_after_bounce(old_headings[fish]):
                    matches.append(np.allclose(new_headings[fish], candidate, rtol=0, atol=1e-12))
                assert any(matches), f"a solitary fish turned without a wall (option {option})"
                if not matches[0]:
                    bounces += 1
                # Option A, no bounce: the fish moved exactly speed x dt along its heading.
                if option == "A" and matches[0]:
                    expected = old_positions[fish] + new_headings[fish] * speeds[fish] * settings["dt"]
                    assert np.allclose(new_positions[fish], expected, rtol=0, atol=1e-12)
        assert fish_speeds(model).min() > 0, "a solitary fish stopped swimming"
    assert bounces > 0, "no fish ever reached a wall, so this test proves nothing"
    print(f"Test 8 passed: solitary fish without noise swim straight (options A and C, 100 s); "
          f"{bounces} wall bounces.")


if __name__ == "__main__":
    test_light_off_matches_study_model()
    test_uniform_light_speed()
    test_option_b_speed_limit()
    test_option_c_light_off_matches_option_a()
    test_option_c_decisions()
    test_light_fields()
    test_data_collector()
    test_solitary_fish_swim_straight()
    print("All tests passed.")
