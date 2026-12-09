
"""1. Coefficient of variation (CV=standard deviation/mean) of the outcome for 2, 3, ... 30 runs.
   When the CV stops changing, more runs do not make the estimate of the variation any better.
2. Power analysis: how many runs per condition are needed to detect a given difference between two conditions.
Run in terminal:  python number_of_runs.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.power import TTestIndPower

pilot = pd.read_csv("pilot4.csv").rename(columns={"cond": "condition", "b_last": "outcome"})
labels = {"A": "A: school", "B": "B: solitary fish", "ori=1.5": "orientation radius 1.5 BL"}

#Standard deviation / mean (Coefficient of variation, CV) for an increasing number of runs (runs in the order of their seed)
plt.figure(figsize=(5, 3.2))

for condition, label in labels.items():
    outcomes = pilot[pilot.condition == condition].sort_values("seed").outcome.values
    cv_per_n = []

    for n in range(2, 31):
        first_n = outcomes[:n]
        cv_per_n.append(first_n.std(ddof=1) / first_n.mean())

    #first number of runs from which the CV stays within 10 % of its value at 30 runs
    final_cv = cv_per_n[-1]
    stable_from = None

    for i in range(len(cv_per_n)):
        if all(abs(cv / final_cv - 1) <= 0.10 for cv in cv_per_n[i:]):
            stable_from = i + 2
            break

    print(condition, "CV at 30 runs: %.2f, stable (within 10 %%) from %d runs" % (final_cv, stable_from))
    plt.plot(range(2, 31), cv_per_n, label=label)


plt.xlabel("Number of runs")
plt.ylabel("Coefficient of variation")
plt.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig("fig_cv.png", dpi=200)


#Power(probability of detecting a true effect of a given size at a given alpha) analysis (two-sided t test)
def cohens_d(a, b):
    pooled_sd = (((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)) ** 0.5
    return (a.mean() - b.mean()) / pooled_sd

school = pilot[pilot.condition == "A"].outcome
solitary = pilot[pilot.condition == "B"].outcome
power = TTestIndPower()

d = abs(cohens_d(solitary, school))
print("\nPilot effect school vs solitary: d = %.1f" % d)
print("Runs per condition needed for this effect (alpha = .05): %.1f" % power.solve_power(effect_size=d, alpha=0.05, power=0.8))


# We compare 12 shortened radius conditions with the school, so alpha is divided by 12 (Bonferroni).
# Smallest difference that still matters to us: one standard deviation (d = 1).
print("Runs per condition to detect d = 1 (alpha = .05/12): %.1f" % power.solve_power(effect_size=1.0, alpha=0.05 / 12, power=0.8))

for n in (20, 30):
    print("Smallest d detected with %d runs (alpha = .05/12): %.2f" % (n, power.solve_power(nobs1=n, alpha=0.05 / 12, power=0.8)))
