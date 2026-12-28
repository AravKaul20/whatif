# WhatIf

**A robot that finds its way through a busy crowd, and expects people to react to it.**

Click anywhere on the crossing and the robot goes there. Ten times a second it tries out 144 routes, imagines how the people nearby would respond to each one, and takes the best it finds. Then switch off its idea that people react, and watch the same crossing again.

**[Play it in your browser](https://aravkaul20.github.io/whatif/demo/)** or **[read the story on one page](https://aravkaul20.github.io/whatif/demo/story.html)**

[![A robot planning its way through a simulated crowd, seen from above](docs/crossing.png)](https://aravkaul20.github.io/whatif/demo/)

I ran both versions through the same simulated crossings, which neither had seen before: 2,000 at rush hour and 600 packed.

| The robot expects people to | Rush hour: bumped someone | Time | Packed: bumped someone | Time |
| --- | --- | --- | --- | --- |
| Just keep walking | 3.9% | 10.1 s | 8.8% | 11.0 s |
| React to it | **3.1%** | **9.5 s** | **5.3%** | **10.1 s** |

These numbers are from the crowd I built the robot in. On average, expecting reactions saves time. In a packed crowd it also prevents bumps; at rush hour, that difference could be luck. It isn't winning by barging through, because slightly fewer people had to make way for it.

**My first version bumped into someone more than twice as often** (6.9% at rush hour). I looked at how the bumps happened: most of the people it hit had just changed direction, as people do to avoid each other, and it expected them to walk straight on. Now it expects people to make way for each other, plans ten times a second instead of three, and worries less about bumps far ahead.

**Does it only work in the crowd I built it in?** I tried it, unchanged, in three crowds that move by other rules. You can pick them in the demo.

| Crowd | First version bumped someone | This one did |
| --- | --- | --- |
| Careful: people turn early if they would soon collide | 2.6% | 1.7% |
| Gap finders: people head for the clearest gap | 4.1% | 2.5% |
| Unpredictable: groups, sudden stops, changes of mind | 12.5% | 6.3% |

It didn't pass, because my rule asked for a clear improvement in all three, and in the careful crowd it could be luck. But it didn't fall apart either, and it was faster in every crowd.

**What about real people?** I also sent it through [recordings of real people](https://doi.org/10.34735/ped.2013.4) walking through a crossing in Germany, made by Forschungszentrum Jülich.

- **My rule for how people avoid each other is wrong about real people.** It guesses where someone will be 1.5 seconds later with an error of 35 cm. Assuming they walk straight on gives 32 cm. In my simulated crowd the rule helps, so it had learned how my simulation walks.
- **The robot still bumped into people less often than my first version:** on 56% of 1,148 trips instead of 61%. Both are high because recorded people can't see the robot, so nobody ever makes way.
- **I learned a better rule from the recordings.** People sway, so the robot should watch someone for a full second before judging their direction, and people take on the pace of those ahead. On other runs, not used to learn it, the new rule misses by 32 cm, walking straight on by 35 cm and my old rule by 40 cm. The robot also bumped into slightly fewer people with it (50.5% of trips against 53.4%), but only just beyond luck.
- **Then I built a crowd that walks like the recorded people,** and it's now the first one in the demo. They sway, turn little, and slow down rather than swerve. On recordings I hadn't used to build it, it matched far better than any of my other crowds. How they react to the robot is still my own guess.
- **The better guess didn't make a better driver.** In 2,000 crossings through that crowd, the robot bumped into someone in 2.7% with the new rule and 2.1% with the old one, so it kept the old one. My first version did in 3.4%.

Two limits: no real person has reacted to this robot yet, because the demo's people are simulated and the recorded ones couldn't see it. And "best" means the best route found in the time it had. [Every number is here](docs/plans/the-crossing.md), including the ideas that didn't work.

# What I learned first

**How can you tell if a robot really understands people, or only looks like it does?**

Before the crossing, I trained a model to predict how people will react to a robot's plan before the robot moves. It looked good on the first test. Then I tried to break it, and it broke. That's why the robot above uses a simple rule instead of a trained model.

**[See the tests that caught it](https://aravkaul20.github.io/whatif/demo/first.html)**

[![Three simulated robots crossing the same street, seen from above](docs/demo.png)](https://aravkaul20.github.io/whatif/demo/first.html)

*The first robot has just hit someone. This is a street where the model did well. In others, it's the one that crashes.*

## What happened

| Test | Result |
| --- | --- |
| Predict reactions in the simulation it learned in (1 is perfect, 0 is no better than "nobody reacts") | 0.39 |
| Predict reactions of simulated people who follow different rules | −0.17 |
| Find real people responding when a real robot turns | 51.4%, where luck gives 50.6% |
| Drive a robot down 600 new simulated streets | Did not pass |
| Learn from five kinds of simulated people, then predict people who follow new rules | −0.06, did not pass |
| Remember three earlier meetings with a person, then predict their next reaction, with new rules | −0.20, did not pass |

The driving test, with its pass rule fixed before the run:

| The robot's guess about people | Streets where it hit someone | Time to cross |
| --- | --- | --- |
| Everyone keeps walking | 6.7% | 9.07 s |
| The model, knowing the robot's plan | 4.8% | 9.33 s |
| The model, not knowing the plan | **2.8%** | 9.34 s |

To pass, the model that knows the plan had to hit clearly fewer people than the first robot without being slower. Its lead could be luck, and it was slower. The surprise is the last row: knowing the robot's plan was the whole idea, and the model did better without it.

So predicting where people are going helped. Predicting how they would react did not. All the driving is simulated, so none of this says a robot is safe around real people.

## Humbler, not wiser

Would meeting more kinds of people fix it? I trained 25 more models on one to five kinds of simulated people, then tested them all on people who follow new rules.

| Kinds of people it learned from | Score (0 is "nobody reacts") | Size of its guesses against the truth | Match in direction (1 is perfect, 0 is chance) |
| --- | --- | --- | --- |
| 1 | −0.24 | 47% | −0.03 |
| 2 | −0.17 | 41% | 0.01 |
| 3 | −0.12 | 34% | 0.00 |
| 4 | −0.11 | 30% | 0.01 |
| 5 | −0.06 | 23% | 0.00 |

The score rose at every step, which looks like progress. But the guesses only got smaller. They never pointed the right way more often. The models learned to say less, not to read people.

## Bolder, not wiser

What if the robot could get to know you? I trained five models that remember up to three earlier meetings with the same person.

| What it remembers | Score where it learned | Score with people who follow new rules | Size of its guesses there |
| --- | --- | --- | --- |
| Nothing | 0.10 | −0.03 | 19% |
| One meeting | 0.36 | −0.14 | 43% |
| Two meetings | 0.43 | −0.18 | 45% |
| Three meetings | 0.47 | −0.20 | 46% |
| Three meetings with someone else | −0.28 | −0.21 | 46% |

Where it learned, memory worked, and swapping in a stranger's memories ruined it. So it really had learned to use what it knows about a person. With people who follow new rules, every extra meeting made it more confident and more wrong. Perhaps it took new behaviour for the closest thing it already knew, but I haven't tested that.

**[Walk past one of these robots yourself](https://aravkaul20.github.io/whatif/demo/you.html)** and see where it thinks you'll go. The model runs in your browser.

## Seven checks worth running

1. **Test it somewhere it didn't learn.** A second simulation has people who follow different rules.
2. **Take away the clever part.** Train the same model without the robot's plan and compare.
3. **Compare it with plain caution.** A simple robot told to leave more space got slower but no safer.
4. **Plant a reaction you know is there.** A made-up 10 cm sidestep was hidden in the real recordings. The test found it in 94% of tries, so it could have found a real one.
5. **Fix the pass rule before looking.** The driving test's rule was committed before the run, so the fewer crashes couldn't be called a win afterwards.
6. **Ask if it got wiser or just quieter.** A better score can come from smaller guesses, so check their size and direction separately.
7. **Swap in a stranger's memories.** If nothing changes, the model isn't really using them. Then repeat the swap somewhere it didn't learn.

[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) has every rule and result, including the ones that failed.

## Try the demo

Three robots cross the same street side by side: one assumes everyone keeps walking, one uses the model, and one can see the future. [Open it in your browser](https://aravkaul20.github.io/whatif/demo/first.html), or run it from a copy of this repo with Python and nothing else:

```bash
python -m http.server 8377 --directory demo
```

Then open http://localhost:8377.

## How the trained model works

The model is a small transformer that learns, for each person:

$$p(\text{what they do next} \mid \text{what just happened},\ \text{the robot's plan})$$

It sees the person's path and which way their head points, because someone who hasn't noticed the robot won't make way for it. To drive, the robot tries many paths, imagines how people would move for each one, and takes the best.

## Run the code

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac or Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/train_toy.py --inputs head
```

The install picks up a CPU build of PyTorch on some systems. For an NVIDIA GPU, install PyTorch first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

## Where things are

| Path | What it holds |
| --- | --- |
| `docs/RESEARCH.md` | The question, prior work, and what would prove the idea wrong |
| `docs/ROADMAP.md` | The five stages and the test each one has to pass |
| `docs/EXPERIMENTS.md` | Exact comparisons, grading rules, and results so far |
| `docs/DATA.md` | Datasets, licences, and known problems |
| `docs/CONCEPTS.md` | The ideas you need, in the order you need them |
| `docs/DECISIONS.md` | Choices made and why |
| `docs/plans/` | Step-by-step build plan for the current stage |
| `src/whatif/` | The code |
| `scripts/` | Things you run |
| `results/` | The numbers behind every table |
| `demo/` | The demo pages. `crossing.js` holds the crowd and the robot, `crowds.js` the four other crowds, and `kit/` the drawing style, with its own licences |

## Status

Finished: the crossing (the robot works; expecting reactions clearly saves time, and clearly prevents bumps only in some crowds), the toy world (passed), the test on real recordings (not passed), the driving test (not passed), learning from many kinds of people (not passed) and remembering people (not passed). Work on whole bodies and longer predictions is on hold. The [roadmap](docs/ROADMAP.md) has the details.

## Credit

The real recordings are [THÖR-MAGNI](https://zenodo.org/records/10407223), used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are not copied here. The crossing recordings are [Crossing, 90 degree angle](https://doi.org/10.34735/ped.2013.4) by Forschungszentrum Jülich, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and are not copied here either.
