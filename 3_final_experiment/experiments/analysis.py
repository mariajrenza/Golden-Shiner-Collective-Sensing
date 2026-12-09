import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

data = pd.read_csv("results.csv")

def cohens_d(a, b):
    SDpooled = (((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)) ** 0.5 #pooled standard ceviation is the weighted (by the degrees of freedom) average of sd from two or more groups(we assume that there is the same variance in the two groups)
    return (a.mean() - b.mean()) / SDpooled

# SDpooled: combine the two sample variances, weighting each by its sample size minus one,
# then take the square root to get a *shared sd*.

school = data[data.condition == "A"].outcome #here we split the groups so we can monitor the different conditions
solitary = data[data.condition == "B"].outcome



#A run is successful if its brightness is more than 2 SD below the mean of the solitary fish (they reach the dark region)
limit = solitary.mean() - 2 * solitary.std(ddof=1)  #cutoff for deeming a run successful is two sample sd's
data["success"] = data.outcome < limit                # below the average brightness of the solitary-fish runs
print("Success limit: %.3f" % limit)



#1: school versus solitary fish
test = stats.ttest_ind(school, solitary, equal_var=False)   #this is basically the welch test, we don't assume equal variance

print("\nH1: school M = %.3f (SD %.3f), solitary M = %.3f (SD %.3f)" % (school.mean(), school.std(ddof=1), solitary.mean(), solitary.std(ddof=1)))
print("    t(%.1f) = %.2f, p = %.2g, Cohen's d = %.2f" % (test.df, test.statistic, test.pvalue, cohens_d(school, solitary)))



#every condition against the school (A)
NUMBER_OF_COMPARISONS = 12
rows = []
for condition in data.condition.unique():
    runs = data[data.condition == condition]  ##compare each condition's mean brightness with baseline A using Welch's t-test.
    p = stats.ttest_ind(runs.outcome, school, equal_var=False).pvalue # ttest_ind == Welch's test
    rows.append({
        "condition": condition,
        "mean": runs.outcome.mean(),
        "sd": runs.outcome.std(ddof=1),
        "d_vs_A": cohens_d(runs.outcome, school),  #positive d_vs_A means brighter than A. e.g. (keep in mind) B − A is +4.18, while A-B is -4.18 "
        "p_bonferroni": min(1.0, p * NUMBER_OF_COMPARISONS),    #we run a lot of simulations so it's suggested to check for false positives (bonferroni checks for the family wise error rate)
        "success_%": 100 * runs.success.mean(),
        "works_%": 100 * runs.works.mean(),
        "together": runs.together.mean(),
    })



table = pd.DataFrame(rows)
print()
print(table.round(3).to_string(index=False))
table.to_csv("results_table.csv", index=False)

# ---- Figure (named fig_results): all runs per condition ----
fig, panels = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
settings = [("rep", "Repulsion radius (BL)", [0.5, 0.4, 0.3, 0.2, 0.1]),
            ("ori", "Orientation radius (BL)", [3.0, 2.5, 2.0, 1.5, 1.0]),
            ("att", "Attraction radius (BL)", [5.5, 5.0, 4.0, 3.5, 3.0])]


# . blue dots: avg brightness over the final third of each run.
# ` black ticks: avg brightness across runs at each radius.
# - red dashed line: avg brightness for solitary-fish runs (condition B).
for panel, (short, label, radii) in zip(panels, settings):
    for radius in radii:
        name = "A" if radius == radii[0] else short + "=" + str(radius)   #the first radius is the full radius (condition A)
        outcomes = data[data.condition == name].outcome
        panel.scatter([radius] * len(outcomes), outcomes, s=5, alpha=0.35, color="tab:blue")
        panel.plot([radius], [outcomes.mean()], "k_", markersize=14)
    panel.axhline(solitary.mean(), color="tab:red", linestyle="--", linewidth=1)
    panel.set_xlabel(label, fontsize=8)
panels[0].set_ylabel("Mean brightness, last third", fontsize=8)



plt.tight_layout()
plt.savefig("fig_results.png", dpi=200)
