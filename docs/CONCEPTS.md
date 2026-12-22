# Concepts

Each section needs only the ones before it.

## 1. A scene

One scene is 4 seconds, cut into 40 frames of 0.1 s. The first 10 frames are the **history**, which the model sees. The last 30 are the **future**, which it predicts.

At frame $t$:

- $x_t$ is where the person is on the floor, in metres
- $b_t$ is their body: 23 points in 3D, measured from $x_t$
- $r_t$ is where the robot is

The robot's **plan** is $r_{11}, \dots, r_{40}$: where the robot intends to be. The robot knows this, because it is the robot's own plan.

## 2. A world model

pushblock-mbrl learned $\hat{s}_{t+1} = f(s_t, a_t)$: given the block and a push, where does the block end up?

Here the state is the person and the action is the robot's plan:

$$\hat{x}_{11:40} = f(\underbrace{x_{1:10},\, b_{1:10}}_{\text{the person so far}},\ \underbrace{r_{1:40}}_{\text{the robot, including its plan}})$$

One difference matters. A block always responds to the same push in the same way. A person might step left, step right or stop. So the model has to describe several possible futures, not one.

## 3. Several futures from one model

Feed the model a list of random numbers $z$ along with the scene. A different $z$ gives a different future:

$$\hat{x}^{(m)} = f(\text{scene},\, z^{(m)}), \qquad m = 1, \dots, M$$

One $z$ covers the whole body and all 30 frames. If each frame had its own, the person would dodge left in one frame and right in the next.

## 4. The model: a causal transformer

**Token.** A list of 64 numbers describing one frame. There are 40, one per frame. History tokens hold the person and the robot. Future tokens hold only the robot's plan, because the person's future is what we want to predict.

**Attention.** Each token looks at the other tokens, decides which ones matter, and mixes in what they hold. So a future frame can look back and notice that the head turned towards the robot 0.4 seconds ago.

**Causal mask.** Token $t$ may only look at tokens $1$ to $t$. Without this, the model could use the robot's swerve at frame 35 to explain a step at frame 20. Real people cannot see a plan. They only see what the robot has done so far.

## 5. Grading a set of futures: CRPS

**Why not average distance?** If someone goes left half the time and right half the time, the safest single guess is straight ahead, which never happens.

**Why not the closest of K guesses?** Scatter guesses everywhere and one will land close. That rewards guessing wildly.

**CRPS** (continuous ranked probability score) has two parts:

$$\text{CRPS} = \underbrace{\frac{1}{M}\sum_{m} \left|\hat{x}^{(m)} - x\right|}_{\text{how far off the guesses are}} \;-\; \underbrace{\frac{1}{2M(M-1)}\sum_{m}\sum_{n} \left|\hat{x}^{(m)} - \hat{x}^{(n)}\right|}_{\text{how spread out they are}}$$

Lower is better. The first part pulls guesses towards the truth. The second rewards spread. The best score comes from spreading out exactly as much as you are unsure.

**Worked example.** The truth is $1$.

| Guesses | First part | Second part | CRPS |
| --- | --- | --- | --- |
| $0$ and $0$ | $\frac{1+1}{2} = 1$ | $0$ | $1$ |
| $0$ and $2$ | $\frac{1+1}{2} = 1$ | $\frac{2+2}{2 \cdot 2 \cdot 1} = 1$ | $0$ |

Both sets of guesses are off by 1 each. The second was honest about being unsure, so it scores better.

**Spread ratio** checks the same thing directly:

$$\text{spread ratio} = \frac{\text{spread of the guesses}}{\text{typical error}}$$

$1$ is honest. Below $1$ is overconfident.

## 6. Grading a reaction

This is the main number in the project.

Replay one person with two robot plans, $A$ and $B$. The true reaction is how much their path moved:

$$\Delta = x^{B} - x^{A}$$

Ask the model for the same thing, using the same $z$ for both plans so the only difference is the plan:

$$\hat{\Delta} = \frac{1}{M}\sum_m \left(\hat{x}^{B,(m)} - \hat{x}^{A,(m)}\right)$$

Then:

$$\text{reaction score} = 1 - \frac{\sum \lVert \hat{\Delta} - \Delta \rVert^2}{\sum \lVert \Delta \rVert^2}$$

| Score | Meaning |
| --- | --- |
| $1$ | Predicted every change perfectly |
| $0$ | No better than saying nobody ever reacts |
| Below $0$ | Worse than saying nobody reacts |

It has the same form as $R^2$ in statistics, measured against "no change".

**Why a normal error score misses this.** Most people mostly keep walking. A model can score well on path error while getting every reaction wrong, because reactions are a small part of the total movement.

## 7. Why recordings mislead: confounding

Suppose a careful driver swerves around people who are not paying attention, and drives straight at people who are.

| Person | Driver | What happens |
| --- | --- | --- |
| Not paying attention | Swerves | Person walks on |
| Paying attention | Goes straight | Person steps aside |

A model trained on this learns "when the robot swerves, people do not react". That is true in the recording. It is useless for planning, because the swerve did not cause it. The hidden cause, attention, drove both.

A hidden cause that affects both the action and the result is a **confounder**. There are two ways to deal with it:

- **Choose the robot's action at random.** Then nothing hidden can drive it. The toy world does this.
- **Let the model see the confounder.** If head direction shows attention, a model that sees the head can tell the two groups apart. This is one reason H2 matters.

The toy world has a `polite` robot that drives like this on purpose, so we can measure the damage.

## 8. A second trap: the driver as a crystal ball

The driver reacts to people too. If someone stops, the driver soon stops. So the robot's path at frame 25 holds a hint about what the person did at frame 20. A model can use that hint to predict later frames and look as if it understands reactions.

The check: someone who never sees the robot cannot react to it. If the plan improves predictions for them as well, the model is reading the driver.

## 9. Planning with CEM (Stage 2)

This is the same cross-entropy method as pushblock-mbrl:

1. Make 200 random robot paths.
2. Imagine $M$ futures for each one.
3. Score each path: progress to the goal, minus closeness to people, minus how much the futures disagree.
4. Keep the best 20, and make 200 new paths similar to those.
5. Repeat a few times, take the first step of the best path, then start again.

The disagreement term is what lets the robot hold back when it is unsure.
