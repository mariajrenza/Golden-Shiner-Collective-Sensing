# Collective gradient sensing in simulated golden shiner schools

**How does a school of fish find the dark when no single fish knows where the dark is?**

A golden shiner cannot sense which way the water gets darker. It only knows how bright it is where it swims. A school of shiners still finds the dark part of a tank. This repository is the whole story of how we rebuilt that effect as a multi-agent system and then pushed on it: from the papers and the mathematics, through many checks of the school itself, to a final experiment of 420 runs that asks how much of the social interaction the effect really needs.

Course project for *Multi-Agent Systems* (Tilburg University, 2026), Group 10. Written in Python with [Mesa 3](https://mesa.readthedocs.io/).

<p align="center">
  <img src="docs/figures/tank_view.png" alt="The 3D view of the model: 20 fish in a tank whose floor is shaded by the light" width="430">
</p>

## The project in one minute

- **The mechanism.** Fish swim fast in bright water and slow in dark water, and they stay close to each other. Nothing else. The group as a whole then drifts into the dark (Berdahl et al. 2013).
- **The model.** Each fish is an agent with three zones around it: it swims away from fish that are too close, copies the heading of fish at a middle distance, and swims towards fish that are far (Couzin et al. 2002). Light only sets its speed.
- **First, the school.** Before adding light we checked the school on its own with seven model checks and eight trials. That gave us a fixed definition of "the school works" and three rules of thumb about time step, speed and crowding.
- **Result 1.** A school of 20 agents ends in much darker water than 20 solitary agents: mean light 0.098 against 0.261 (Cohen's d = 4.18). 29 of 30 school runs were successful, against 1 of 30 solitary runs.
- **Result 2.** When we shorten one interaction range at a time, repulsion is the most sensitive (the effect is lost after a reduction of about 20 to 40 %), then attraction (35 to 45 %), and orientation is the most robust (50 to 65 %).
- **The condition.** All of this needs a strong difference in speed between bright and dark water. With speeds of 0.5 to 1.0 BL/s we found no effect; with 0.2 to 1.0 BL/s it is very large.

## The story in one picture

```mermaid
flowchart TD
    P["<b>The papers</b><br/>Couzin 2002 · Berdahl 2013 · Puckett 2018<br/>Katz 2011 · Tunstrøm 2013 · Hein 2015"]
    M["<b>The model</b><br/>three zones around every fish, in Mesa"]
    S1["<b>Stage 1</b> · the school before the light<br/>7 checks and 8 trials: when does a school work?"]
    S2["<b>Stage 2</b> · light exploration<br/>2 light fields, 200 runs"]
    S3["<b>Stage 3</b> · the final experiment<br/>14 conditions, 420 runs"]
    S4["<b>Stage 4</b> · report and appendix"]
    P --> M --> S1
    S1 --> S2
    S1 --> S3
    S2 -. "same lesson: a strong speed contrast" .-> S3
    S3 --> S4
```

| Stage | Folder | What it answers |
|---|---|---|
| 1 | [`1_school_model/`](1_school_model/) | Is our school a school? Which parameters matter, and why? |
| 2 | [`2_light_exploration/`](2_light_exploration/) | A side study: does a group find the dark in two different light fields, and how should fast fish be handled? |
| 3 | [`3_final_experiment/`](3_final_experiment/) | The experiment of the report: how far can each interaction range shrink? |
| 4 | [`4_report/`](4_report/) | The appendix notebook handed in with the report. |

The rest of this page tells the story in order. Each part says what we asked, what we did, what we found and what we decided.

---

## 1. The puzzle

Many animal groups do things that no single member can do. Collective gradient sensing is a clean example. Berdahl et al. (2013) put golden shiners, small freshwater fish that prefer dark water, in a tank with a moving dark patch. Single fish were bad at staying in the patch. Large groups were good at it. The surprising part is how: the fish did not seem to measure the direction of the gradient at all. Each fish only changed its **speed** with the local light, and kept reacting to its **neighbours**.

Why is that enough? Think of a school that lies across the border between bright and dark water. The fish on the bright side swim fast, the fish on the dark side swim slowly, and all of them try to stay together and aligned. The fast side swings around the slow side, so the whole group turns towards the dark, like a car turns when the wheels on one side spin faster. No fish computes this. The "sensor" exists only at the level of the group. Hein et al. (2015) call this distributed sensing.

That is what makes it a good multi-agent problem: simple agents, local information, no leader, and a group ability that we can switch on and off by changing the interaction rules.

## 2. The papers we stand on

| Paper | What we took from it |
|---|---|
| **Couzin et al. (2002)**, *Collective memory and spatial sorting in animal groups* | The agent itself: three zones (repulsion, orientation, attraction), repulsion has priority, the time step is the reaction time of the animal. Also the idea that changing a zone width changes the collective state (swarm, mill, polarized school). |
| **Berdahl et al. (2013)**, *Emergent sensing of complex environments by mobile animal groups* | The phenomenon and the mechanism: speed depends on light, social forces do the rest. The **solitary-fish control**: the same fish without social interaction. |
| **Puckett et al. (2018)**, *Collective gradient sensing in fish schools* | The numbers for golden shiners (their Table S1): zones of 0.5, 3 and 5.5 body lengths, 8 decisions per second, 270° vision, a turn limit and a small heading error, speeds from 1 to 25 cm/s. Orientation and attraction are added as raw sums (their SI eq. 7). |
| **Katz et al. (2011)**, *Inferring the structure and dynamics of interactions in schooling fish* | How real shiners interact: they regulate speed, and neighbours are usually 1.5 to 2 body lengths apart. We used it to test speed regulation and to judge how realistic the model is. |
| **Tunstrøm et al. (2013)**, *Collective states, multistability and transitional behavior in schooling fish* | Polarization and rotation as the two order parameters, and the thresholds 0.35 and 0.65 that separate swarm, mill and polarized school. |
| **Hein et al. (2015)**, *The evolution of distributed sensing and collective computation in animal populations* | The frame: the group as a sensor that no individual has. |

<p align="center">
  <img src="docs/figures/zones.png" alt="The three zones around one fish, drawn to scale" width="720">
</p>

## 3. The model, in formulas

Distances are in body lengths (BL; 1 BL is about 5 cm). Agent *i* has a position $`P_i = (x_i, y_i)`$, a heading $`h_i`$ (a unit vector) and a speed $`s_i`$. For a neighbour *j*, $`d_{ij}`$ is the distance and $`u_{ij}`$ the unit vector from *i* to *j*.

**Three sums, one per zone** (Couzin et al. 2002; Puckett et al. 2018):

```math
R_i = -\sum_{j:\; d_{ij} < r_r} u_{ij}
\qquad
O_i = \sum_{j:\; r_r \le d_{ij} < r_o} h_j
\qquad
A_i = \sum_{j:\; r_o \le d_{ij} \le r_a} u_{ij}
```

**Repulsion comes first.** If any neighbour is inside the repulsion zone, the agent only avoids. Otherwise it adds the other two sums, so it follows both where its neighbours are going and where they are:

```math
h_i^{*} =
\begin{cases}
R_i \,/\, \lVert R_i \rVert & \text{if some neighbour is closer than } r_r \\[4pt]
(O_i + A_i) \,/\, \lVert O_i + A_i \rVert & \text{otherwise}
\end{cases}
```

If there is no neighbour, or the sums cancel exactly, the agent keeps its heading.

**Light sets the speed, and nothing else** (Berdahl et al. 2013; Puckett et al. 2018). $`L(y_i)`$ is the light at the agent's own position, from 0 (dark) to 1 (bright):

```math
s_i = s_{\min} + L(y_i)\,(s_{\max} - s_{\min})
\qquad\qquad
P_i \leftarrow P_i + s_i \, h_i^{*} \, \Delta t
```

All agents decide from the same snapshot and then all move at the same time, so the order of the agents does not matter. At a wall, position and heading are mirrored.

**How we measure a school** (Tunstrøm et al. 2013). With $`c`$ the centre of the group and $`\hat{r}_i`$ the unit vector from $`c`$ to agent *i*:

```math
\text{polarization} = \Big\lVert \frac{1}{N}\sum_i h_i \Big\rVert
\qquad\qquad
\text{rotation} = \Big\lvert \frac{1}{N}\sum_i \hat{r}_i \times h_i \Big\rvert
```

Polarization is 1 when all fish point the same way. Rotation is 1 when they swim in a perfect circle around the centre.

**Three rules of thumb that we worked out ourselves** (stage 1). The papers only hint at them (Puckett et al. 2018 mention over-crowding and the low time resolution), and they shaped every later decision:

```math
\ell = s\,\Delta t
\qquad\qquad
d_{\text{closest}} \approx r_r - 2\,\ell
\qquad\qquad
N_{\max} \approx 0.9\left(\frac{r_o}{r_r}\right)^{2}
```

- **Step length** $`\ell`$: how far a fish swims between two decisions. When the turn limit and the noise are given per decision, the school depends on speed and time step only through this product.
- **Closest approach**: two fish that swim towards each other come $`2\ell`$ closer in one decision, so they can get as close as $`r_r - 2\ell`$ before they react.
- **Crowding**: attraction pulls the group together until it is about $`r_o`$ wide. A circle of that size holds about $`N_{\max}`$ fish without anyone inside another fish's repulsion zone. For our radii that is about 33 fish.

| Parameter | Value in the final model | Where it comes from |
|---|---|---|
| Number of agents *N* | 20 | Within the group sizes of Puckett et al. (16 to 128); well below crowding |
| Arena | 20 × 20 BL, reflecting walls | The light stripes are defined over a height of 20 BL |
| Time step Δt | 0.125 s | The reaction time of the fish: 8 decisions per second (Puckett et al. 2018) |
| Radii $`r_r, r_o, r_a`$ | 0.5, 3.0, 5.5 BL | Fitted to golden shiners (Puckett et al. 2018, Table S1) |
| Speed range | 0.2 to 1.0 BL/s | Lowest speed of Puckett et al.; the highest keeps the step length at 0.125 BL (stage 1) |
| Field of view, turns, noise | 360°, instant turns, no noise | The simplest baseline, so the school itself is deterministic |

## 4. What the papers leave open, and what we asked

We did not want to repeat the papers. We used them as a starting point and looked for what they do not say.

| The papers give | What we added |
|---|---|
| The three-zone rules (Couzin) | Our own implementation in Mesa, tested with 21 hand-built cases in which we know the right answer from the geometry |
| Parameters for golden shiners (Puckett, Table S1) | A test of whether those parameters give a working school in our code, adding one of them at a time |
| A time step, given as a number | What the time step *means*: it is the reaction time, only the step length matters, and that explains when fish collide |
| Order parameters and state thresholds (Tunstrøm) | A fixed definition of "the school works", written down before any experiment ran |
| Experiments with 16 to 128 fish | A crowding rule that explains why our model turns into a swarm above about 33 fish |
| A moving, noisy dark patch | Static light fields with a known layout, so that runs can be compared |
| The solitary-fish control (Berdahl) | The same control in every light experiment, plus a prediction of what a single fish can do by slowing down alone |
| The effect, and how it depends on group size | **A new question: how much interaction does the effect need?** |

**Our questions.**

- **Before light.** When does the school work, and which parameters really matter?
- **First light** (stage 2). Do groups find the dark better than solitary fish in two different light fields, also when the dark is not next to a wall? What do we do about fish that swim too fast?
- **The report** (stage 3). *Under which interaction conditions does collective gradient sensing emerge?* How far can each of the three ranges be reduced before a school of 20 no longer finds the dark better than solitary agents?
  - **H1.** The school finds the dark region better than solitary agents.
  - **H2.** Repulsion and orientation matter most, and attraction least.

## 5. Stage 1: is it a school?

*Folder: [`1_school_model/`](1_school_model/). Every number and decision is in [`checks/README.md`](1_school_model/checks/README.md).*

A light experiment is only worth something if the school behaves for the right reasons. So we first spent a long time on the school alone.

| Step | What we asked | What we found | What we decided |
|---|---|---|---|
| Model checks 01 to 07 | Does the code do what the rules say? | All checks pass. Polarization is 0.87 with all rules and 0.22 without social rules. But some random starts end in two groups. | The rules work. Look at the broken groups. |
| Trials one to three | Why do some groups look broken? Why do results change with the time step? | The groups were not breaking, they were still assembling: all 30 random starts came together within 180 s (median 28.5 s). But smaller time steps never made the results settle. | Give groups time, or start from an assembled group. Three times the verdict was "not ready for light". |
| The key insight | Is the time step a numerical error to remove? | No. In this model one time step is one decision. A smaller step is a fish that reacts faster: a different fish, not a more exact one. | Δt = 0.125 s is fixed, as in the papers. |
| Trial four | Do the paper parameters work in our code? | Yes for 20 fish at 1 BL/s. With 64 fish the group is always a swarm. It never mills with Puckett's turn limit. | Use Puckett's radii. Keep the group small. |
| Trial five | Do the choices the papers do not discuss matter? | Update order, nearest neighbours only and equal weights do not. Without orientation there is never a school. | Keep the simplest choices. |
| Trial six | What do speed and time step change? | Only their product, the step length. The school works up to 0.125 BL per decision; at 0.25 BL no seed works and fish collide. | Speed and time step are one parameter. Fast fish are a problem. |
| Trial seven | Which rules and parameters are essential? | $`r_r`$, $`r_o`$ and *N* are very sensitive, and crowding explains all three in the same way. A group that is already together does not need attraction to stay together. | Keep all three rules, Puckett's radii and 20 fish. |
| Trial eight | Is the damage from fast swimming permanent? | No: groups recover, and there is no memory. But fast phases give collisions and lost fish exactly where light acts. | Light needs a way to handle fast fish. |

<p align="center">
  <img src="1_school_model/checks/trial_six_dt_and_speed/figures/part_b_step_length.png" alt="Trial six: the school against the step length" width="860">
</p>

*Trial six. On the horizontal axis is the step length. On the left, the share of seeds in which the school works: it falls from 1 to 0 between 0.125 and 0.25 BL. The collision panel (bottom, middle) shows why.*

**What "the school works" means.** This definition was fixed in code before trials four to eight ran, and the final experiment uses the same thresholds. In the last third of a run:

1. **together:** at least 95 % of the fish are in one group during at least 90 % of the time;
2. **no collisions:** some pair is closer than 0.25 BL in at most 5 % of the time;
3. **ordered:** polarization or rotation is at least 0.65.

**Why the step length rule matters so much.** With $`r_r = 0.5`$ BL, the closest approach $`r_r - 2\ell`$ reaches our collision threshold of 0.25 BL exactly at $`\ell = 0.125`$ BL, which is 1 BL/s at 8 decisions per second. Puckett's fish swim up to 5 BL/s in bright light. In a model with points instead of bodies, that is far beyond the range in which the school holds. This one result decided how light could be added.

## 6. Stage 2: first light, an exploration

*Folder: [`2_light_exploration/`](2_light_exploration/). A side study: it is not part of the final experiment or of the report.*

Stage 1 ended with a plan: add light without touching the validated model, measure how often the fish are too fast, and choose between three options with a rule fixed in advance.

- **A:** Puckett's model as it is, 0.2 to 5 BL/s.
- **B:** the same, but never faster than 1.6 BL/s.
- **C:** a fish decides every 0.125 s, or earlier, so that it never swims more than 0.125 BL between two decisions.

We tried two light fields: a **wall gradient** (bright at one wall, dark at the other) and a **dark spot** in the middle of the tank, where walls cannot help. Every configuration ran with 10 seeds, with solitary fish as the control, 200 runs in total.

<p align="center">
  <img src="2_light_exploration/figures/heatmaps.png" alt="Where the fish spend their time: groups against solitary fish, in two light fields" width="640">
</p>

*Where the fish are in the last 150 s. Left: groups of 20. Right: 20 solitary fish. Groups gather in the dark; solitary fish stay spread over the tank.*

| What we asked | What we found (mean light at the fish, mean ± SE) |
|---|---|
| Are the fish too fast with A? | Yes: faster than 1.6 BL/s during 10.7 % of the time in the gradient and 84.1 % in the dark spot. By the rule, C became the main option. |
| Do groups beat solitary fish? | Yes, clearly. Gradient: 0.122 ± 0.014 against 0.270 ± 0.004. Dark spot: 0.376 ± 0.036 against 0.856 ± 0.002. |
| Is it only the walls? | No. In the dark spot all 10 groups reached the dark, far from any wall. |
| Does a single fish find the dark? | A little, by spending more time where it is slow. This matches the simple prediction "time in a place is proportional to 1 / speed" to within 0.012. It is not sensing. |
| Does it hold with other options? | Only partly. With the narrow speed range of 0.5 to 1.0 BL/s the effect is gone in both fields. |
| What are the side effects? | With A in the dark spot, fish collide during 32 % of the time. With C there are no collisions. |

**What we took from it.** The effect is real in our model, it is collective, and it does not need a wall. But it needs a strong difference in speed, and option C buys a clean school at a price: light then changes two things at once, the speed and how often a fish decides.

## 7. Stage 3: the final experiment

*Folder: [`3_final_experiment/`](3_final_experiment/). This is the experiment of the report.*

For the final experiment the group chose the simplest design that could answer the research question.

<p align="center">
  <img src="docs/figures/light_field.png" alt="The striped light field and the speed it gives at each height" width="720">
</p>

- **The light** is made of horizontal stripes. It depends only on height, so it gives no direction cue and every run has the same layout.
- **The speed** goes from 0.2 BL/s in the dark to 1.0 BL/s in full light. The top speed keeps the step length at 0.125 BL, the largest step length at which the school still worked reliably in stage 1. So no fish is ever "too fast", and the options A, B and C are not needed.
- **The school** is the plain three-zone model: 360° vision, instant turns, no noise.

**Pilots first.** The first pilots used the speed range of the first light draft, 0.5 to 1.0 BL/s. The school was no darker than solitary fish (0.389 against 0.377, 30 runs each). With 0.2 to 1.0 BL/s the difference was large at once, so the range was changed. That is the same condition that stage 2 found. The final runs have 6000 steps; pilots with 3000 and 9000 steps gave similar results. A small pilot of the radii showed that the chosen steps go from "no effect" to "failure".

**How many runs?** A run starts from random positions, so one run is one observation and every condition needs many. A power analysis on a pilot of 30 runs (two-sided t-test, power 80 %) showed that the difference between school and solitary fish is so large (d = 4.2) that 3 runs would be enough. But the 12 shortened conditions are each compared with the school, so the significance level is divided by 12 (Bonferroni). Then 30 runs per condition are needed to detect a difference of one standard deviation, and 20 runs would only detect d ≥ 1.2. So: **14 conditions × 30 runs = 420 runs**.

**What is measured.** The outcome of a run is the mean light at the positions of the fish in the last third of the run. Lower is darker. A run is *successful* when its outcome is more than two standard deviations below the mean of the solitary fish, that is below 0.197. We also record whether the school still works, with the definition of stage 1.

**The statistics.** H1: Welch's t-test between school and solitary fish. H2: Welch's t-test of each shortened condition against the school, with every p-value multiplied by 12, and Cohen's d as effect size:

```math
d = \frac{\bar{x}_1 - \bar{x}_2}{s_p}
\qquad
s_p = \sqrt{\frac{(n_1 - 1)\,s_1^2 + (n_2 - 1)\,s_2^2}{n_1 + n_2 - 2}}
```

<p align="center">
  <img src="3_final_experiment/experiments/fig_results.png" alt="Brightness of every run when one radius is shortened" width="860">
</p>

*Every dot is one run. The black bar is the condition mean, and the dashed line is the mean of the solitary fish. The rightmost point of each panel is the full school. The full table is in [`3_final_experiment/`](3_final_experiment/README.md#the-results).*

## 8. What we found

**H1 is supported: the school senses what the individual cannot.** Mean light was 0.098 (SD 0.045) for the school and 0.261 (SD 0.032) for solitary fish, Welch's t(52.3) = −16.2, p < .001, d = 4.18. Twenty-nine of 30 school runs were successful, against 1 of 30 solitary runs.

**H2 is only partly supported: the three ranges are not equally important, but not in the order we expected.**

| Range | What happened when we shortened it | Success falls below 50 % |
|---|---|---|
| **Repulsion** (0.5 BL) | The most sensitive. Already at 0.4 BL the school is worse (87 % successful, d = 1.25); at 0.3 BL only 43 %. At 0.2 and 0.1 BL the fish collide in 99 to 100 % of the measured moments and there is no working school left. | between 0.4 and 0.3 BL (a reduction of 20 to 40 %) |
| **Attraction** (5.5 BL) | No difference down to 4.0 BL. At 3.5 BL 73 % successful; at 3.0 BL, where the attraction zone is gone, 37 %. | between 3.5 and 3.0 BL (35 to 45 %) |
| **Orientation** (3.0 BL) | The most robust. At 2.5 and 2.0 BL the schools were even *darker* than the full school (d = −1.50 and −0.79). At 1.5 BL the runs split (57 %), and at 1.0 BL the school falls apart (17 %). | between 1.5 and 1.0 BL (50 to 65 %) |

So repulsion matters most, as we expected. Orientation, which we expected to matter just as much, can be cut in half before the effect is lost. Attraction, which we expected to matter least, sits in between.

## 9. Reflection

**What surprised us.**

- **"Broken" groups were only slow.** For a while we thought the model had a bug, because some groups were split. They had simply not come together yet. We almost added rules to force them together, and we are glad we did not.
- **A smaller time step did not make the model more exact.** Three trials tried to make the results converge. They could not, because in this model the time step is behaviour. Reading the papers again with that question in mind, the answer was there: both treat the time step as the reaction time of the fish.
- **Shorter orientation ranges gave darker schools.** We cannot explain this yet. One thing to look at first: these schools were also less stable (the share of runs in which the school works falls from 100 % to 97 % and 77 %).
- **Attraction is not needed to be a school, but it is needed to sense.** Stage 1 showed that a group that is already together stays together with repulsion and orientation alone. The final experiment shows the other half: without an attraction zone the school still works in 100 % of the runs, but only 37 % of them find the dark. Being a school and sensing as a school are two different things.
- **The speed contrast is everything.** Two separate lines of work, the exploration of stage 2 and the group's pilots, ran into the same wall: with 0.5 to 1.0 BL/s nothing happens. The social rules alone do not create the effect. They only turn a difference in speed into a turn of the group.

**How the stages hold each other up.** The final experiment looks simple, and that is because of stage 1. The top speed of 1 BL/s comes from the step length rule. The thresholds for a working school come from the definition fixed before trial four. The choice of 20 agents comes from the crowding rule. Without that work we could not tell a real loss of sensing from a school that had simply stopped being a school. The last column of the results table exists for exactly that reason.

**What we would do differently, and what the results do not show.**

- One light layout, one group size, two dimensions, 360° vision, instant turns and no noise. The parts of Puckett's model that we validated in stage 1 (270° vision, the turn limit, the heading error) are not in the final experiment.
- In the final field the dark stripe touches a wall. Stage 2 suggests that groups also find a dark region away from the walls, but that was with a wider speed range and a different way of handling fast fish, so it is not proof for the final model.
- Only one range was shortened at a time, and only four values per range, so every threshold is an interval and not a number.
- The speed range was changed after a pilot, and "successful" is defined relative to the solitary fish. The percentages depend on both choices.
- Agents are points. The model has no bodies, so "collision" is something we count, not something the model prevents.
- In the model, neighbours are about 0.6 BL apart and faster fish are less ordered. Real shiners keep 1.5 to 2 BL and are more ordered when they swim faster (Katz et al. 2011; Tunstrøm et al. 2013).

**What we learned about doing this kind of work.**

1. Check the model before the experiment. Most of our time went there, and it is the reason we trust the rest.
2. Fix definitions, thresholds and decision rules before running, and do not move them afterwards.
3. One run is one observation. Seeds, not time steps, are the sample.
4. Always run the control without interaction. Solitary fish also end in darker water than a random place, just by being slow there. Without the control we would have counted that as sensing.
5. Write down the failures. "Not ready for light", three times in a row, is part of the result.

## 10. Conclusions

- A school of simple agents that only sense the light where they are finds the dark much better than the same agents alone. The sensing is a property of the group.
- It emerges only when speed depends strongly on light and when the three interaction ranges are not shortened too much.
- The three ranges are not equally important: the effect is lost when repulsion is reduced by about 20 to 40 %, attraction by about 35 to 45 %, and orientation by about 50 to 65 %.
- Staying together as a school and sensing as a school are not the same. A group can do the first without the second.

**Next steps.** Shorten several ranges at once; use the moving, noisy light of Berdahl et al. (2013); test other group sizes and a dark region away from the walls with the final model; add the blind sector and gradual turning; and find out why shorter orientation ranges gave darker schools.

---

## Run it yourself

Python 3.11. From the repository root:

```
python -m pip install -r requirements.txt

python 1_school_model/checks/study_code/test_study_model.py     # stage 1: 10 tests
python 2_light_exploration/test_light_model.py                  # stage 2: 8 tests
cd 3_final_experiment/experiments && python analysis.py         # stage 3: the statistics of the report
```

Each stage folder has its own README with the details. The 3D view needs two more packages (`pyvista` and `vtk`): `python 3_final_experiment/Visualisation.py`.

Two notes on reproducibility. A run is fully set by its seed on one computer; on another computer single school runs can differ a little, because tiny rounding differences grow in a group of interacting fish, while the condition means agree (we checked this, see [`3_final_experiment/`](3_final_experiment/README.md#run-it-again)). And the model of stage 1 is the model exactly as it was before the light: the final model with `lightField=None` gives the same fish, step for step.

## Repository map

```
1_school_model/          the school without light: model, 7 checks, 8 trials, first notebook, early prototypes
2_light_exploration/     side study: two light fields, options A, B and C, 200 runs
3_final_experiment/      the final model, the 3D view, pilots, 420 runs, statistics
4_report/                the appendix notebook handed in with the report
docs/                    the figures of this page and the script that draws them
```

## Team

All five members chose the research topic, the environment and the model together.

| Who | Main part |
|---|---|
| **María José Renza** | Theoretical framework (the literature, the zone model with its equations and parameters), the Couzin interaction logic, the validation checks and parameter studies of stage 1, the light exploration of stage 2, project organisation, and this repository |
| **Jacopo Di Paola** | The light field and the light-dependent speed rule; the analysis of the final experiments; also helped check the maths |
| **Fabio Catellani** | The speed and the time-step handling; the analysis of the final experiments |
| **Doruk Çavuşoğlu** | The 3D visualization in PyVista |
| **Maja Stief** | The report and the analysis of the final experiments |

The group's own repository, with the files as they were handed in, is [JacopodiPaola/Multi-Agent-Systems-Project-2026](https://github.com/JacopodiPaola/Multi-Agent-Systems-Project-2026). This repository keeps its commit history and adds the earlier stages and the story around them.

Generative AI tools were used in this project for explanations, automating checks and parts of the visualization code. Each member declared their own use in the report, and the appendix notebook repeats it next to each part of the code.

## References

- Berdahl, A., Torney, C. J., Ioannou, C. C., Faria, J. J., & Couzin, I. D. (2013). Emergent sensing of complex environments by mobile animal groups. *Science, 339*(6119), 574–576. https://doi.org/10.1126/science.1225883
- Couzin, I. D., Krause, J., James, R., Ruxton, G. D., & Franks, N. R. (2002). Collective memory and spatial sorting in animal groups. *Journal of Theoretical Biology, 218*(1), 1–11. https://doi.org/10.1006/jtbi.2002.3065
- Hein, A. M., Rosenthal, S. B., Hagstrom, G. I., Berdahl, A., Torney, C. J., & Couzin, I. D. (2015). The evolution of distributed sensing and collective computation in animal populations. *eLife, 4*, e10955. https://doi.org/10.7554/eLife.10955
- Katz, Y., Tunstrøm, K., Ioannou, C. C., Huepe, C., & Couzin, I. D. (2011). Inferring the structure and dynamics of interactions in schooling fish. *Proceedings of the National Academy of Sciences, 108*(46), 18720–18725. https://doi.org/10.1073/pnas.1107583108
- Puckett, J. G., Pokhrel, A. R., & Giannini, J. A. (2018). Collective gradient sensing in fish schools. *Scientific Reports, 8*, 7587. https://doi.org/10.1038/s41598-018-26037-9
- ter Hoeven, E., Kwakkel, J., Hess, V., Pike, T., Wang, B., rht, & Kazil, J. (2025). Mesa 3: Agent-based modeling with Python in 2025. *Journal of Open Source Software, 10*(107), 7668. https://doi.org/10.21105/joss.07668
- Tunstrøm, K., Katz, Y., Ioannou, C. C., Huepe, C., Lutz, M. J., & Couzin, I. D. (2013). Collective states, multistability and transitional behavior in schooling fish. *PLoS Computational Biology, 9*(2), e1002915. https://doi.org/10.1371/journal.pcbi.1002915
