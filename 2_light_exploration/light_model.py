"""The light phase: light fields, the light-dependent speed, LightFish and LightModel.

This file builds on the study code (checks/study_code/study_model.py), which builds on
shiner_model.py. Neither of them is changed: we only import them.

What is new here:
    - two light fields, WallGradient and DarkSpot, and a Uniform field for the tests;
    - the speed rule: fish swim faster in bright light (Berdahl et al. 2013; Puckett et al. 2018);
    - a switch with the options of checks/README.md ("Final Decision for Next Steps"):
        "A"       Puckett as it is: every fish decides every 0.125 s, at 0.2 to 5 BL/s;
        "B"       the same as A, but never faster than 1.6 BL/s;
        "C"       every fish decides every 0.125 s, or earlier, so that it never swims
                  more than 0.125 BL between two of its decisions;
        "narrow"  like A, but with speeds from 0.5 to 1.0 BL/s (the values of Jacopo's draft);
    - a Mesa DataCollector that records the group once per simulated second.
"""

from pathlib import Path
import math
import sys

import numpy as np
from mesa.datacollection import DataCollector

# The school model (shiner_model.py) and the study code live in the first stage of this
# repository, in the folder 1_school_model next to this one.
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent / "1_school_model"
if not (REPOSITORY_ROOT / "shiner_model.py").is_file():
    raise FileNotFoundError("1_school_model/shiner_model.py was not found next to this folder.")

# Let Python import the study code (study_model.py then puts the repository root on sys.path too).
STUDY_CODE_FOLDER = REPOSITORY_ROOT / "checks" / "study_code"
if str(STUDY_CODE_FOLDER) not in sys.path:
    sys.path.insert(0, str(STUDY_CODE_FOLDER))

from study_model import StudyFish, StudyModel
from study_tools import (
    COLLISION_DISTANCE, PUCKETT_SETTINGS, fish_positions, measure_moment, option_value, rules_from_text,
)
from shiner_model import reflect


# ---------------------------------------------------------------------------
# Constants (every number used below, with where it comes from)
# ---------------------------------------------------------------------------

# Light levels.
BRIGHT = 1.0
DARK = 0.0

# The arena: 28 x 28 BL (Puckett et al. 2018, Table S1: 140 cm; study_tools.PUCKETT_SETTINGS).
ARENA_SIZE = PUCKETT_SETTINGS["arena"]

# DarkSpot: light rises from 0 at the centre to 1 at this distance (fixed in the light phase plan).
DARK_SPOT_RADIUS = 7.0         # BL

# Area averages are computed on a grid of 280 x 280 points (10 points per BL).
GRID_POINTS = 280
# The darkest 10 % of the arena (used for fraction_in_darkest_tenth and time_to_dark_s).
DARKEST_FRACTION = 0.10

# The speed rule: speed = MIN_SPEED + light * (MAX_SPEED - MIN_SPEED)
# (Berdahl et al. 2013; Puckett et al. 2018: 1 to 25 cm/s, with 1 BL = 5 cm).
MIN_SPEED = 0.2                # BL/s in complete darkness
MAX_SPEED = 5.0                # BL/s in full light

# The fastest speed without collisions at 8 decisions per second: step length 0.2 BL
# (checks/README.md, chapter 6). Option B never swims faster; fraction_fast counts fish above it.
SAFE_SPEED_LIMIT = 1.6         # BL/s

# The "narrow" speed range of Jacopo's draft (shiner_model.py: minimumSpeed and maximumSpeed).
NARROW_MIN_SPEED = 0.5         # BL/s
NARROW_MAX_SPEED = 1.0         # BL/s

# One decision every 0.125 s (Puckett et al. 2018, Table S1). One call to model.step()
# always means this much time, for every option.
DECISION_INTERVAL = PUCKETT_SETTINGS["dt"]     # s

# Option C: no fish swims more than 0.125 BL between two decisions (the step length at 1 BL/s,
# checks/README.md, "Final Decision for Next Steps", point 2).
MAX_STEP_LENGTH = 0.125        # BL
# One tick is the time a fish at the top speed needs to swim MAX_STEP_LENGTH.
TICK_LENGTH = MAX_STEP_LENGTH / MAX_SPEED                  # 0.125 / 5 = 0.025 s
TICKS_PER_STEP_EXACT = DECISION_INTERVAL / TICK_LENGTH     # 0.125 / 0.025 = 5
assert abs(TICKS_PER_STEP_EXACT - round(TICKS_PER_STEP_EXACT)) < 1e-9, "one step must be a whole number of ticks"
TICKS_PER_STEP = round(TICKS_PER_STEP_EXACT)               # 5
# A tiny margin so that floor() is not fooled by rounding errors (0.99999999 instead of 1).
ROUNDING_MARGIN = 1e-9

# Record the group once per simulated second: every 8 steps.
RECORD_INTERVAL = 1.0          # s
STEPS_PER_RECORD = round(RECORD_INTERVAL / DECISION_INTERVAL)

OPTIONS = ["A", "B", "C", "narrow"]


# ---------------------------------------------------------------------------
# 1a. Light fields
# ---------------------------------------------------------------------------

class WallGradient:
    """Light that changes in a straight line along y: 1 (bright) at y = 0 and 0 (dark) at the top wall.

    Based on Jacopo's draft (LightImplementation in shiner_model.py on develop): light values are
    given at boundary heights and np.interp draws a straight line between them. It is written again
    here, not imported, because shiner_model.py must stay as it is.
    """

    def __init__(self, arena_size=ARENA_SIZE):
        self.name = "WallGradient"
        self.arena_size = arena_size
        self.boundary_y = [0.0, arena_size]
        self.boundary_light = [BRIGHT, DARK]

    def brightness(self, x, y):
        """Light at (x, y), between 0 and 1. It does not depend on x. Works for numbers and arrays."""
        return np.interp(y, self.boundary_y, self.boundary_light)


class DarkSpot:
    """A dark spot in the middle of the tank, away from the walls.

    light = min(1, d / 7), where d is the distance (BL) to the centre of the arena (14, 14):
    0 at the centre, 1 at 7 BL from the centre and everywhere farther away.
    """

    def __init__(self, arena_size=ARENA_SIZE):
        self.name = "DarkSpot"
        self.arena_size = arena_size
        self.centre_x = arena_size / 2
        self.centre_y = arena_size / 2

    def brightness(self, x, y):
        """Light at (x, y), between 0 and 1. Works for numbers and arrays."""
        distance = np.sqrt((x - self.centre_x) ** 2 + (y - self.centre_y) ** 2)
        return np.minimum(BRIGHT, distance / DARK_SPOT_RADIUS)


class Uniform:
    """The same light everywhere (only for tests and controls)."""

    def __init__(self, level, arena_size=ARENA_SIZE):
        self.name = f"Uniform({level})"
        self.arena_size = arena_size
        self.level = level

    def brightness(self, x, y):
        """The same level at every point. Works for numbers and arrays."""
        return np.full(np.shape(x), float(self.level))


def light_grid(field, arena_size):
    """The light at the centres of a fine grid of GRID_POINTS x GRID_POINTS cells."""
    cell_size = arena_size / GRID_POINTS
    coordinates = (np.arange(GRID_POINTS) + 0.5) * cell_size
    x, y = np.meshgrid(coordinates, coordinates)
    return field.brightness(x, y)


def area_average_light(field, arena_size):
    """Mean light over the whole arena: the light a fish would see if it were at a random place."""
    return float(light_grid(field, arena_size).mean())


def darkest_tenth_threshold(field, arena_size):
    """The light value below which the darkest 10 % of the arena lies."""
    return float(np.quantile(light_grid(field, arena_size), DARKEST_FRACTION))


# ---------------------------------------------------------------------------
# 1b and 1c. The speed rule and the options
# ---------------------------------------------------------------------------

def speed_from_light(light, option):
    """Swimming speed (BL/s) for a light level between 0 (dark) and 1 (bright)."""
    # "narrow": the slow speed range of Jacopo's draft.
    if option == "narrow":
        return NARROW_MIN_SPEED + light * (NARROW_MAX_SPEED - NARROW_MIN_SPEED)

    # A, B and C: Puckett's range, 0.2 to 5 BL/s.
    speed = MIN_SPEED + light * (MAX_SPEED - MIN_SPEED)

    # B: never faster than the speed without collisions.
    if option == "B":
        speed = min(speed, SAFE_SPEED_LIMIT)
    return speed


def ticks_until_next_decision(speed):
    """Option C: after how many ticks a fish that swims at `speed` decides again.

    As many ticks as possible without swimming more than MAX_STEP_LENGTH, but at least 1
    and at most TICKS_PER_STEP (one decision every 0.125 s, as in Puckett).
    At 5 BL/s this is 1 tick (40 decisions per second); at 1 BL/s or slower, 5 ticks (8 per second).
    """
    ticks = math.floor(MAX_STEP_LENGTH / (speed * TICK_LENGTH) + ROUNDING_MARGIN)
    if ticks < 1:
        ticks = 1
    if ticks > TICKS_PER_STEP:
        ticks = TICKS_PER_STEP
    return ticks


# ---------------------------------------------------------------------------
# 1d. The fish and the model
# ---------------------------------------------------------------------------

class LightFish(StudyFish):
    """A golden shiner whose speed depends on the light at its own position."""

    # Jacopo's draft (parent class GoldenShiners) reads model.lightField and copies nextSpeed into speed
    # in its advance(); so we never call the parent decide()/advance() and keep speed = next_speed = nextSpeed.

    def __init__(self, model, space, position=(0, 0), speed=1.0):
        super().__init__(model, space, position=position, speed=speed)
        self.light = model.light_at(self.position)      # light where the fish is (recorded)
        self.planned_direction = self.direction.copy()  # heading chosen in the last decision
        self.decisions_since_record = 0                 # for decisions_per_second

        # Only used by option C.
        self.ticks_until_next_decision = 0              # 0 = decide in the next tick
        self.distance_since_decision = 0.0              # BL swum since the last decision
        self.longest_distance_between_decisions = 0.0   # checked in test 5

    def choose_speed(self):
        """Light off: the speed of the settings (1 BL/s). Light on: the speed for the light here."""
        if not self.model.light_on:
            return self.base_speed
        light = self.model.light_at(self.position)
        return speed_from_light(light, self.model.option)

    def plan(self):
        """Choose the next heading and speed from the old state of all fish (nothing moves yet)."""
        # The heading: the social rules, turn limit and noise of the study model, unchanged.
        self.planned_direction = self.turn_toward(self.social_direction(self.get_neighbors()))

        # The speed: from the light where the fish is now.
        self.next_speed = self.choose_speed()
        self.nextSpeed = self.next_speed

    def decide(self):
        """Options A, B and narrow: plan, and compute where the fish will be after 0.125 s."""
        self.plan()
        position = self.position + self.planned_direction * self.next_speed * self.model.dt
        self.next_position, self.next_direction = reflect(position, self.planned_direction, self.model.bounds)

    def advance(self):
        """Options A, B and narrow: commit the planned position, heading and speed."""
        self.position = self.next_position.copy()
        self.direction = self.next_direction.copy()
        self.speed = self.next_speed
        self.nextSpeed = self.next_speed
        self.decisions_since_record += 1

    def commit_decision(self):
        """Option C: start swimming with the planned heading and speed, and start the countdown."""
        self.direction = self.planned_direction.copy()
        self.speed = self.next_speed
        self.nextSpeed = self.next_speed
        self.decisions_since_record += 1

        # Remember the longest distance between two decisions, then start counting again.
        if self.distance_since_decision > self.longest_distance_between_decisions:
            self.longest_distance_between_decisions = self.distance_since_decision
        self.distance_since_decision = 0.0

        # The speed only changes at a decision, so we can already say when the next one comes.
        self.ticks_until_next_decision = ticks_until_next_decision(self.speed)

    def swim_one_tick(self):
        """Option C: swim speed x tick along the heading, bouncing off the walls."""
        position = self.position + self.direction * self.speed * TICK_LENGTH
        self.position, self.direction = reflect(position, self.direction, self.model.bounds)
        self.distance_since_decision += self.speed * TICK_LENGTH


class LightModel(StudyModel):
    """StudyModel with a light field, the A/B/C/narrow switch and a DataCollector.

    light_field          WallGradient, DarkSpot or Uniform.
    option               "A", "B", "C" or "narrow".
    study_model_options  the options of StudyModel (width, height, speed, n_fish, seed, dt, zones,
                         turn limit, noise, initial_spread, ...), passed on unchanged.

    The light starts OFF: every fish then swims at the settings speed, exactly like StudyModel
    (test 1). Call switch_light_on() to start the light.
    """

    def __init__(self, light_field, option="A", **study_model_options):
        # Check the options, because a typo would otherwise silently do something else.
        if option not in OPTIONS:
            raise ValueError(f"option must be one of {OPTIONS}.")
        if study_model_options.get("speed_sd", 0.0) != 0 or study_model_options.get("speed_gain", 0.0) != 0:
            raise ValueError("In the light model the light sets the speed, so speed_sd and speed_gain must be 0.")
        if study_model_options.get("update", "synchronous") != "synchronous":
            raise ValueError("The light model only has the synchronous update.")

        # StudyModel builds the arena and the fish (and sets self.lightField = None).
        super().__init__(**study_model_options)
        if self.dt != DECISION_INTERVAL:
            raise ValueError("One step must be 0.125 s for every option, so dt must be 0.125 s.")
        arena_size = self.bounds[0, 1]
        if self.bounds[1, 1] != arena_size or light_field.arena_size != arena_size:
            raise ValueError("The arena must be square and the light field must have the same size.")

        # Our light. It has its own name: self.lightField stays None, so Jacopo's draft never uses it.
        self.light_field = light_field
        self.light_on = False
        self.option = option
        self.area_average_light = area_average_light(light_field, arena_size)
        self.darkest_tenth_light = darkest_tenth_threshold(light_field, arena_size)

        self.replace_study_fish_by_light_fish()

        # The DataCollector, the same way as shiner_model.py: record_state() measures the group ONCE
        # and stores the numbers in self.metrics; the reporters only read them.
        self.time_of_last_record = 0.0
        self.metrics = {}
        self.datacollector = DataCollector(
            model_reporters={
                "time_s": lambda model: model.metrics["time_s"],
                "light_on": lambda model: model.metrics["light_on"],
                "mean_light": lambda model: model.metrics["mean_light"],
                "fraction_fast": lambda model: model.metrics["fraction_fast"],
                "fraction_in_darkest_tenth": lambda model: model.metrics["fraction_in_darkest_tenth"],
                "polarization": lambda model: model.metrics["polarization"],
                "rotation": lambda model: model.metrics["rotation"],
                "largest_fraction": lambda model: model.metrics["largest_fraction"],
                "closest_pair": lambda model: model.metrics["closest_pair"],
                "collision": lambda model: model.metrics["collision"],
                "centroid_x": lambda model: model.metrics["centroid_x"],
                "centroid_y": lambda model: model.metrics["centroid_y"],
                "decisions_per_second": lambda model: model.metrics["decisions_per_second"],
            },
            agent_reporters={
                "x": lambda fish: fish.position[0],
                "y": lambda fish: fish.position[1],
                "speed": "speed",
                "light": "light",
            },
        )
        self.record_state()

    def replace_study_fish_by_light_fish(self):
        """Put a LightFish in the place of every StudyFish, with the same position, heading and speed.

        StudyModel always creates StudyFish, and we may not change it. Creating a fish draws one
        random number (its heading), which the old fish already has, so we save the random generator
        before and restore it after. The light model then draws exactly the same random numbers as
        StudyModel (test 1 checks this).
        """
        saved_random_state = self.rng.bit_generator.state
        old_fish_list = list(self.agents)
        for old_fish in old_fish_list:
            position = old_fish.position.copy()
            heading = old_fish.direction.copy()
            speed = old_fish.speed
            old_fish.remove()
            new_fish = LightFish(self, self.space, position=position, speed=speed)
            new_fish.direction = heading
            new_fish.next_direction = heading.copy()
            new_fish.planned_direction = heading.copy()
        self.rng.bit_generator.state = saved_random_state

    def switch_light_on(self):
        """From now on, each fish chooses its speed from the light at its next decision."""
        self.light_on = True

    def light_at(self, position):
        """The light (0 to 1) at one position. We read the field also while the light is off."""
        return float(self.light_field.brightness(position[0], position[1]))

    def step(self):
        """0.125 s of time, for every option."""
        if self.option == "C":
            self.step_in_ticks()
        else:
            # A, B and narrow: all fish plan from the same old state, then all fish move.
            self.agents.do("decide")
            self.agents.do("advance")

        if self.steps % STEPS_PER_RECORD == 0:
            self.record_state()

    def step_in_ticks(self):
        """Option C: one step of 0.125 s made of TICKS_PER_STEP ticks of 0.025 s."""
        fish_list = list(self.agents)
        for _ in range(TICKS_PER_STEP):
            # 1. The fish whose countdown has reached 0 decide in this tick.
            deciding_fish = []
            for fish in fish_list:
                if fish.ticks_until_next_decision == 0:
                    deciding_fish.append(fish)

            # 2. They all plan from the same old state (synchronous, as in the rest of the model)...
            for fish in deciding_fish:
                fish.plan()

            # 3. ...and then they all commit.
            for fish in deciding_fish:
                fish.commit_decision()

            # 4. Every fish swims one tick.
            for fish in fish_list:
                fish.swim_one_tick()

            # 5. Every countdown goes down by 1.
            for fish in fish_list:
                fish.ticks_until_next_decision -= 1

    # -- Recording -----------------------------------------------------------

    def record_state(self):
        """Measure the group once, let the DataCollector copy the numbers, and reset the counters."""
        for fish in self.agents:
            fish.light = self.light_at(fish.position)
        self.metrics = self.measure_group()
        self.datacollector.collect(self)

        self.time_of_last_record = self.metrics["time_s"]
        for fish in self.agents:
            fish.decisions_since_record = 0

    def measure_group(self):
        """All model-level measurements of this moment."""
        # Polarization, rotation, largest group and closest pair come from study_tools,
        # so they are measured exactly as in trials four to eight.
        moment = measure_moment(self)
        centroid = fish_positions(self).mean(axis=0)
        time_s = self.steps * self.dt
        return {
            "time_s": time_s,
            "light_on": self.light_on,
            "mean_light": self.mean_light_at_fish(),
            "fraction_fast": self.fraction_faster_than(SAFE_SPEED_LIMIT),
            "fraction_in_darkest_tenth": self.fraction_in_darkest_tenth(),
            "polarization": moment["polarization"],
            "rotation": moment["rotation"],
            "largest_fraction": moment["largest_fraction"],
            "closest_pair": moment["closest_pair"],
            "collision": bool(moment["closest_pair"] < COLLISION_DISTANCE),
            "centroid_x": float(centroid[0]),
            "centroid_y": float(centroid[1]),
            "decisions_per_second": self.mean_decisions_per_second(time_s),
        }

    def mean_light_at_fish(self):
        """Mean light at the positions of the fish."""
        total = 0.0
        for fish in self.agents:
            total += fish.light
        return total / len(self.agents)

    def fraction_faster_than(self, speed_limit):
        """Fraction of fish that swim faster than speed_limit."""
        count = 0
        for fish in self.agents:
            if fish.speed > speed_limit:
                count += 1
        return count / len(self.agents)

    def fraction_in_darkest_tenth(self):
        """Fraction of fish in the darkest 10 % of the arena."""
        count = 0
        for fish in self.agents:
            if fish.light <= self.darkest_tenth_light:
                count += 1
        return count / len(self.agents)

    def mean_decisions_per_second(self, time_s):
        """Decisions per fish per second since the last record (NaN at the start: no time has passed)."""
        seconds = time_s - self.time_of_last_record
        if seconds <= 0:
            return np.nan
        total = 0
        for fish in self.agents:
            total += fish.decisions_since_record
        return total / len(self.agents) / seconds


def build_light_model(settings, seed, field, option, social=True):
    """Create a LightModel from a settings dictionary, in the same way as study_tools.build_model.

    social=False gives solitary fish: the same model without any social rule
    (the control of Berdahl et al. 2013).
    """
    if social:
        rules = rules_from_text(settings["rules"])
    else:
        rules = ()

    return LightModel(
        light_field=field,
        option=option,
        width=settings["arena"],
        height=settings["arena"],
        speed=settings["speed"],
        n_fish=settings["n_fish"],
        seed=seed,
        dt=settings["dt"],
        repulsion_radius=settings["repulsion_radius"],
        orientation_radius=settings["orientation_radius"],
        attraction_radius=settings["attraction_radius"],
        enabled_rules=rules,
        fov_degrees=settings["fov_degrees"],
        turn_per_decision=settings["turn_per_decision"],
        noise_per_decision=settings["noise_per_decision"],
        initial_spread=option_value(settings, "initial_spread"),
        update=option_value(settings, "update"),
        neighbour_mode=option_value(settings, "neighbour_mode"),
        k_neighbours=option_value(settings, "k_neighbours"),
        social_combination=option_value(settings, "social_combination"),
        speed_sd=option_value(settings, "speed_sd"),
        speed_gain=option_value(settings, "speed_gain"),
    )
