import os
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

#simulation.py should be in experiments/, a folder one level below the repo root, or points at folder above repo root if file is in JacopodiPaola/Multi-Agent-Systems-Project-2026.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "checks", "study_code"))

from shiner_model import GoldenShinersModel, field, compute_group_metrics
import study_tools

#Settings that are the same in every experiment
N_FISH = 20
STEPS = 6000  #6000 steps of 0.125 s = 750 s
MEASURE_EVERY = 10  #school measures are taken every 10th step (of last third of the run)
LINK_DISTANCE = 5.5  #fish closer than this are counted as "in one group". They can also be connected through "<5.5BL"-link chain.

ALL_RULES = ("repulsion", "orientation", "attraction")


def run_one(seed, repulsion=0.5, orientation=3.0, attraction=5.5, rules=ALL_RULES,
            min_speed=0.2, max_speed=1.0, steps=STEPS):
    """Run the model once and return the results of this run as a dictionary."""
    ## shiner_model.py provides GoldenShinersModel and the light field.
    # Empty `rules` tuple simulates 20 fish, with social interactions disabled.
    model = GoldenShinersModel(
        n_fish=N_FISH,
        seed=seed,
        repulsion_radius=repulsion,
        orientation_radius=orientation,
        attraction_radius=attraction,
        enabled_rules=tuple(rules),  #an empty tuple for the solitary fish
        minimumSpeed=min_speed,
        maximumSpeed=max_speed,
        lightField=field,)

    brightness = []   #average brightness at the fish positions, one value per step
    school_measures = [] #measures of the school, taken in the last third only
    last_third_starts = steps - steps // 3

    for step in range(steps):
        model.step()

        #the brightness of the light field at the height (y) of every fish
        heights = [fish.position[1] for fish in model.agents]
        brightness.append(field.brightness(np.array(heights)).mean())

        if step >= last_third_starts and (step - last_third_starts) % MEASURE_EVERY == 0:
            distances = study_tools.pair_distances(study_tools.fish_positions(model))
            metrics = compute_group_metrics(model)
            largest_group = study_tools.largest_group_size(distances, LINK_DISTANCE) / N_FISH
            school_measures.append([metrics["Polarization"], metrics["Rotation"], largest_group, distances.min()])

    school_measures = np.array(school_measures)
    polarization = school_measures[:, 0]
    rotation = school_measures[:, 1]
    largest_group = school_measures[:, 2]
    closest_pair = school_measures[:, 3]

    #average brightness in the last third of the run (low=="close to the dark region")
    # This average uses every step in the last third, while school measures are performed every tenth step (in last third).
    outcome = np.mean(brightness[last_third_starts:])

    #share of the measured moments in which the school was together, had a collision, was ordered
    together = np.mean(largest_group >= study_tools.TOGETHER_FRACTION)
    collisions = np.mean(closest_pair < study_tools.COLLISION_DISTANCE)
    ordered = np.mean((polarization >= study_tools.ORDER_THRESHOLD) | (rotation >= study_tools.ORDER_THRESHOLD))

    #a school "works" if it is together, has hardly any collisions and is ordered
        #1 Together: at least 95% of fish are in the largest group in at least 90% of samples.
    #2 Collisions: any pair closer than 0.25 BL (COLLIDING PAIR) counts: we want no more than 5% of samples colliding.
        #3 Ordered: polarization or rotation reaches 0.65 in at least 50% of samples.
    works=bool(together >= study_tools.TOGETHER_TIME and collisions <= study_tools.COLLISION_TIME and ordered >= 0.5)

    return {
        "seed": seed,
        "outcome": outcome,
        "together": together,
        "collisions": collisions,
        "ordered": ordered,
        "works": works,
    }


def run_job(job):
    condition, seed, settings = job
    result = run_one(seed, **settings)
    result["condition"] = condition
    return result


def run_many(jobs, csv_file, workers=2):
    done = set()
    if os.path.exists(csv_file):
        old = pd.read_csv(csv_file)
        done = set(zip(old.condition, old.seed))
    todo = [job for job in jobs if (job[0], job[1]) not in done]
    print(len(todo), "runs to do,", len(done), "already done")

    with Pool(processes=workers, maxtasksperchild=1) as pool:
        for result in pool.imap(run_job, todo):
            has_header = os.path.exists(csv_file)
            pd.DataFrame([result]).to_csv(csv_file, mode="a", header=not has_header, index=False)
            print(result["condition"], result["seed"])
