<h1 align="center">Slither RL</h1>

<p align="center">
A slither.io-style game written in Python, and the reinforcement-learning agents that learned to play it.
</p>

<p align="center">
  <img src="docs/media/hero_ppo_E5.gif" width="720" alt="The best agent (PPO E5) hunting bots and eating the orbs they leave behind">
</p>

<p align="center">
<b>On average, the best agent eats 324 orbs and kills 10 bots per 50-second game.</b><br>
A hand-tuned heuristic manages 200 orbs, and the project's first approach (DQN) managed about 2.<br>
<sub>The clip is the agent's best of 100 test games (48 kills). Clips further down show typical games.</sub>
</p>

```bash
pip install -r requirements.txt
python scripts/play.py        # menu: play, watch the agents, play against them, agents vs agents
```

## What this is

The repository has two parts, deliberately kept apart:

- **The game** (`src/slither/game/`). A pygame clone of slither.io in a walled arena. You steer a snake
  (left / right / boost), eat orbs, and avoid three bot snakes that chase the nearest orb. Energy is
  your score and your life: it starts at 100, drains by 1 every frame (120 frames per second) and
  2 per frame while boosting, and refills with every orb. A longer energy bar means a longer snake.
  You die if your head touches a bot's body, if you hit a wall, or if you run out of energy. A bot dies if
  its head touches *your* body; you get +100 energy and its body turns into orbs.
- **The reinforcement learning** (`src/slither/rl/`). Agents that learn to play from the game alone:
  first a Deep Q-Network (2024–2026, it never really learned), then an egocentric observation and a
  PPO agent written from scratch in PyTorch (December 2026, the agents shown here).

Training and evaluation run headless, so the game code never imports anything from `rl/`. The in-game menu
(`src/slither/app/`) puts the agents back into the game with you.

## From random to hunter: how the agent got here

Each row is one step of the project. The left side has the headline numbers. The clip on the right is
a **typical** test game: the one whose score is closest to that agent's median. The text underneath says
what we learned and what we changed next. All numbers come from the same 100 test games (see
[How results are measured](#how-results-are-measured)).

<table>
<tr>
<td width="45%">
<h3>0 · Random</h3>
<b>1.6</b> orbs · <b>0</b> kills · survives <b>0%</b><br><br>
Random steering. Here only to show the floor.
</td>
<td align="center"><img src="docs/media/random.gif" width="420" alt="Random agent"></td>
</tr>
<tr><td colspan="2">
The energy rule makes this game unforgiving: a snake that does not find food starves in under a
second (100 frames). Eight in ten random games end that way.
</td></tr>

<tr>
<td>
<h3>1 · DQN, 2024</h3>
<b>0.4</b> orbs · <b>0</b> kills · survives <b>0%</b><br><br>
The original agent: a Deep Q-Network on 9 hand-picked numbers, deciding every frame.
</td>
<td align="center"><img src="docs/media/dqn_2024.gif" width="420" alt="DQN 2024 agent"></td>
</tr>
<tr><td colspan="2">
It scores below random: it turns on the spot and starves in every game. The code had real bugs. The
Bellman update indexed the wrong actions, the evaluation script loaded a fresh untrained network instead of
the saved one, and the observation normalised the heading as <code>angle / 2 * π</code>.
</td></tr>

<tr>
<td>
<h3>2 · DQN, 2026 (fixed)</h3>
<b>2.3</b> orbs · <b>0.03</b> kills · survives <b>0%</b><br><br>
The same idea after the fixes: correct Bellman indexing, target network, Double DQN, replay every
step, frame stacking, about 30 tuned training runs.
</td>
<td align="center"><img src="docs/media/dqn_2026.gif" width="420" alt="DQN 2026 agent"></td>
</tr>
<tr><td colspan="2">
A long series of fixes and tuning runs bought about one extra orb. The diagnosis (details <a href="#what-went-wrong-and-what-fixed-it">below</a>) was that the
problem was never the hyperparameters. The agent could not see food reliably, it decided 120 times per
second, and its reward was mostly hunger noise. <b>Decision: start over.</b> First, measure what is
achievable with hand-written players, then rebuild the observation and the learner.
</td></tr>

<tr>
<td>
<h3>3 · Greedy heuristic</h3>
<b>63.5</b> orbs · <b>1.2</b> kills · survives <b>3%</b><br><br>
Hand-written: always steer to the nearest orb.
</td>
<td align="center"><img src="docs/media/greedy.gif" width="420" alt="Greedy heuristic"></td>
</tr>
<tr><td colspan="2">
Almost 30 times the best DQN, with one line of logic. It ignores enemies, so 88% of its games end
head-first in a bot. This became the first bar: <b>a learned agent must beat 64 orbs</b>.
</td></tr>

<tr>
<td>
<h3>4 · Potential-field heuristic</h3>
<b>200.3</b> orbs · <b>3.1</b> kills · survives <b>79%</b><br><br>
Hand-tuned: orbs attract, enemy bodies and walls repel. It reads the full game state.
</td>
<td align="center"><img src="docs/media/potential.gif" width="420" alt="Potential-field heuristic"></td>
</tr>
<tr><td colspan="2">
A strong, careful player and the real target: <b>beat 200 orbs</b>, and ideally kill at least twice as
often (6 per game). A second hand-written player that sees <i>only</i> the new observation vector
scored 167 orbs, so that vector carries enough information to play well. The same baselines showed
that deciding every 4 frames instead of every frame costs a good player almost nothing (200 vs 207 orbs).
</td></tr>

<tr>
<td>
<h3>5 · PPO E2: the kamikaze</h3>
<b>219.0</b> orbs · <b>3.7</b> kills · survives <b>19%</b><br><br>
First PPO agent: egocentric observation, one decision per 4 frames, reward +1 per orb, +5 per kill,
−10 for dying. 10M frames.
</td>
<td align="center"><img src="docs/media/ppo_E2.gif" width="420" alt="PPO E2 agent"></td>
</tr>
<tr><td colspan="2">
It beat the heuristic on food at the first attempt, but it dies in 81% of games, mostly by
driving into bots. Replaying its deaths showed it <i>did</i> see the danger: the danger signal rose for 8
decisions before the crash, and it still charged in with boost on 77% of the time. It perceived the risk and
did not value it. Dying cost −10, about ten orbs, so dying looked cheap.
</td></tr>

<tr>
<td>
<h3>6 · PPO E3a: look further ahead</h3>
<b>257.5</b> orbs · <b>4.1</b> kills · survives <b>43%</b><br><br>
One change: discount factor γ 0.99 → 0.995. The agent's planning horizon goes from about 3 s to about 7 s of game time.
</td>
<td align="center"><img src="docs/media/ppo_E3a.gif" width="420" alt="PPO E3a agent"></td>
</tr>
<tr><td colspan="2">
Better on every metric: orbs +18%, survival more than doubled. Caring about the future made
reckless moves look worse. Still more than half the games end early.
</td></tr>

<tr>
<td>
<h3>7 · PPO E3b: make death expensive</h3>
<b>298.4</b> orbs · <b>4.5</b> kills · survives <b>69%</b><br><br>
One change: death penalty −10 → −50.
</td>
<td align="center"><img src="docs/media/ppo_E3b.gif" width="420" alt="PPO E3b agent"></td>
</tr>
<tr><td colspan="2">
Survival went from 43% to 69%, and orbs and kills went <i>up</i>, not down: an agent that stays alive
has more time to eat. Retrained on two more seeds, this recipe averages <b>273 ± 28 orbs and 63%
survival</b>. Every seed beats the heuristic; this first seed was a lucky one. This became the final recipe.
</td></tr>

<tr>
<td>
<h3>★ 8 · PPO E5: the hunter</h3>
<b>323.8</b> orbs · <b>10.0</b> kills · survives <b>59%</b><br><br>
The E3b recipe, trained 3× longer (30M frames). Checkpoint at 24M frames, chosen on validation games.
</td>
<td align="center"><img src="docs/media/hero_ppo_E5.gif" width="420" alt="PPO E5 agent"></td>
</tr>
<tr><td colspan="2">
Nothing in the reward changed, but with more training the agent found a strategy of its own. Bots grow
as they eat, and a dead bot's whole body turns into orbs. So E5 curls around bots, lets them run into its body, and
then sweeps up the trail they leave. It kills 2.2× more than E3b and 3.2× more than the heuristic,
and eats the most. The cost: survival dropped from 69% to 59%, because hunting is risky.
</td></tr>
</table>

### Dead ends

Two experiments that looked sensible and made things worse. Both are kept because each one ruled out a direction.

<table>
<tr>
<td width="45%">
<h3>PPO E4: pay for kills</h3>
<b>215.1</b> orbs · <b>6.1</b> kills · survives <b>43%</b><br><br>
E3b with the kill bonus raised from +5 to +15.
</td>
<td align="center"><img src="docs/media/ppo_E4.gif" width="420" alt="PPO E4 agent"></td>
</tr>
<tr><td colspan="2">
Kills went up 34%. Orbs dropped 28% and survival fell from 69% to 43%. Buying aggression through the
reward made a reckless hunter. E5 got more kills than this <i>without</i> the bonus, simply by training longer.
</td></tr>

<tr>
<td>
<h3>PPO E6: fear death more</h3>
<b>259.2</b> orbs · <b>2.8</b> kills · survives <b>68%</b><br><br>
E3b with the death penalty doubled again, −50 → −100.
</td>
<td align="center"><img src="docs/media/ppo_E6.gif" width="420" alt="PPO E6 agent"></td>
</tr>
<tr><td colspan="2">
Survival did not move (68% vs 69%). The agent turned passive: orbs −13%, kills −39%. The death penalty had
already done all it could at −50. The remaining deaths need better perception, not a bigger penalty.
</td></tr>
</table>

## What went wrong, and what fixed it

**Why the DQN never learned.** Its value estimates either exploded (to about 2000) or collapsed to zero
from one run to the next, while the score stayed at 1–3 orbs. Stabilising the learner (target network,
Double DQN, gradient clipping, soft updates) tamed the Q-values but not the score. The causes were
upstream of the learner:

- **It could not see.** Directions were in world coordinates, not relative to the snake. The orbs had no
  distances, and a sign error shifted orb positions by a full orb size. The later 12-ray "vision" missed about 80%
  of orbs between rays.
- **It decided 120 times per second.** An orb eaten now is the result of choices made hundreds of
  steps earlier, which is too long a chain to credit. Deciding every 4 frames costs a good player
  nothing (200 vs 207 orbs).
- **Its reward was noise.** Rewarding the change in energy meant hunger (−1 every frame) drowned out
  everything else. Distance-based shaping taught the snake to circle around orbs instead of eating them.
- **Its experiments could not tell good from bad.** A/B tests ran on a single seed, and the "best" model
  was saved by energy, not by test score.

<p align="center"><img src="docs/media/dqn_training.png" width="860" alt="DQN training curves"></p>

**What the restart did differently**

- An **egocentric observation**: everything is relative to the snake's head and heading, with distances
  and sizes.
- **One decision per 4 frames.**
- A **sparse event reward**: orbs, kills, death. No hunger term.
- **PPO** trained on 10 games in parallel.
- **A fixed test protocol and hand-written baselines before any learning**, so every change was judged
  against the same yardstick.

From there, the PPO runs changed one thing at a time:

- **Seeing danger is not the same as avoiding it** (E2). The fix was to change the agent's *values*:
  a longer horizon, then a costlier death.
- **Every reward lever has a price** (E4, E6). The kill bonus bought kills with lives. The bigger death
  penalty bought nothing.
- **Training longer beat reward tweaking** (E5).
- **Validation on 30 games is noisy.** In 5 of the 7 runs of 10M frames, the final checkpoint tested
  better than the "best" one picked on validation (one was a tie). For E4 and E5 it was the other way round. Final numbers always come from the
  100-game test.
- **A single seed can mislead.** E3b scored 298 on seed 0, but 279 and 243 on seeds 1 and 2.

<p align="center"><img src="docs/media/learning_curves.png" width="860" alt="Validation score and survival during PPO training"></p>

<p align="center">
<img src="docs/media/test_scores.png" width="430" alt="Test score of every agent">
<img src="docs/media/death_causes.png" width="430" alt="How each agent's games ended">
</p>

Making training fast enough to iterate was half the work. Caching textures made the simulation 2.3–6×
faster. A profiling pass on the game loop added another 1.85×, for 10M frames in about 22 minutes on a
laptop CPU. Both changes left the game mechanics untouched, which a recorded-trajectory test checks frame by frame.

## Play with the agents

`python scripts/play.py` opens a menu, with a live agents-vs-agents match running in the background.

<p align="center">
<img src="docs/media/menu.png" width="430" alt="Main menu">
<img src="docs/media/menu_agents.png" width="430" alt="Choosing agents">
</p>

| Mode | What happens |
|---|---|
| **Play** | You and three bots, the same game the agents were trained on |
| **Watch an agent** | Any agent (PPO E5 by default) against three bots, exactly as in the tests |
| **Play vs agents** | You against 1–3 agents of your choice, plus the bots |
| **Agents vs agents** | 2–4 agents against each other, plus the bots |

Each agent snake has its own colour and a name tag. You are green, bots are red.

**Controls:** arrows or A / D to steer, Space to boost, Esc for the menu, P to pause, Tab to follow the next
snake, M for the whole map, O to show what the followed PPO agent sees, 1–3 for speed (when you are
not playing).

<p align="center"><img src="docs/media/agents_vs_agents.gif" width="640" alt="Agents vs agents: PPO E5, E4, E2 and the potential-field heuristic"></p>

When two controlled snakes meet, the bot rule applies both ways: your head in my body means you die,
I get +100 energy, and your body turns into orbs. The agents never trained against each other; they treat
other snakes the way they treat bots.

## How the best agent works

<p align="center"><img src="docs/media/observation.gif" width="640" alt="What the PPO agent observes"></p>

The clip shows E5's actual input, drawn by the **O** key:

- **green wedges** — food in each of 16 directions around the head;
- **green lines** — the five nearest orbs;
- **red lines** — enemy bodies within reach;
- **grey rays** — distance to the walls.

| | PPO E5 |
|---|---|
| **Observation** (106 numbers, all relative to the head and heading) | own energy and length, whether it boosted; food in 16 sectors (nearest + total value); 5 nearest orbs (direction, distance, size); danger in 16 sectors (gap to the nearest enemy body segment); 16 wall rays; 3 nearest enemy heads (direction, distance, heading, speed). Enemies are described by motion, not by the bots' target, so the agent learns about enemies in general, not about this particular bot |
| **Actions** | 6: left / right / straight, each with or without boost; one decision per 4 frames |
| **Reward** | +1 per orb, +5 per kill, −50 for dying, nothing else (no hunger penalty) |
| **Learner** | PPO with GAE, written from scratch in PyTorch (`src/slither/rl/ppo.py`, about 270 lines): separate 256×256 tanh actor and critic, γ 0.995, λ 0.95, clip 0.2, 10 parallel games, 512 steps per update, 6 epochs, learning rate 3·10⁻⁴ annealed, reward normalisation |
| **Training** | 24M frames (about 55 hours of game time) on a laptop CPU |

The earlier agents used other inputs: the 2024 DQN saw 9 numbers (heading, nearest orb, nearest enemy
segment, 4 wall distances), and the 2026 DQN saw 14 numbers stacked over 2 frames. Every agent in
`src/slither/rl/zoo.py` can be picked in the menu.

## How results are measured

- **One protocol for everything.** 100 games on seeds 10000–10099, which no agent saw in training, each
  capped at 6000 frames (50 s). The agent plays deterministically (always its most likely action).
  Reported: mean orbs with a 95% bootstrap confidence interval, kills, the share of games survived to
  the cap, and how each game ended.
- **Baselines first.** The greedy and potential-field players set the bar before any agent was trained.
- **One change per experiment**, each compared on the protocol, with the full chain logged in
  [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- **Seed robustness.** The final recipe was retrained on 3 seeds, and the README quotes their average.
- **The game itself was never changed to help the agent.** Performance work is checked by a test that
  replays recorded games frame by frame. The menu's multi-snake arena is checked to reproduce the training game exactly
  when it has one snake.

```bash
python scripts/eval_policy.py --agent ppo_E5        # any agent from src/slither/rl/zoo.py
python -m pytest tests                              # 63 tests
```

## Limitations and next steps

- **Survival tops out around 60–70%.** The target was 90%, and the potential-field heuristic reaches
  79%. Most remaining deaths are collisions with bots, and both reward levers are exhausted. The
  next step is perception: more than 3 enemies, and the shape of their bodies rather than the nearest segment
  per direction.
- **The agents only ever trained against simple bots.** Against each other (in the menu) they are
  playing a game they never saw. Self-play is the natural next experiment.
- 3–6% of games still end in starvation, which deserves a closer look.

## Project layout

```
src/slither/
├── game/        the game engine (never imports rl/); arena.py = the same rules for several snakes
├── rl/          observation, gym-style environment, PPO, heuristics, evaluation, agent registry (zoo.py)
│   └── dqn/     the first approach (DQN), kept runnable
└── app/         the in-game menu
scripts/         play.py, train_ppo.py, eval_policy.py, record.py, plot_run.py, train_control.py, dqn/
models/          ppo_E2 … ppo_E6 (.pt), best_dqn_model.pth and the 2024 DQN models
docs/            EXPERIMENTS.md, media/
tests/           observation, environment, PPO, arena and recorded-trajectory tests
```

<details>
<summary>Training and other commands</summary>

```bash
# train the final recipe (about 22 min per 10M frames on 10 CPU processes)
python scripts/train_ppo.py --run-id my_run --gamma 0.995 --r-death -50 --total-frames 30000000
python scripts/train_control.py pause    # free the CPU for a while, then: resume
python scripts/plot_run.py internal_docs/experiments/runs/my_run   # learning curves

# record a clip
python scripts/record.py --agents ppo_E5 --seed 10071 --focus kills --out clip.gif

# the first approach
python scripts/dqn/train.py
```
`requirements.txt` pins a CUDA build of PyTorch. Training runs on the CPU, so a CPU build works too.
</details>

## Credits

- Game code based on [Code with Jango](https://www.youtube.com/@CodeWithJango)'s
  [Programming Slither.io in Python](https://www.youtube.com/watch?v=hVR9S_ucIIQ&list=PLAHuYeKGeprmeOtMUln1oapvEiLjIhD3h) series.
- The first DQN agent was based on [Patrick Loeber](https://www.youtube.com/@patloeber/search?query=snake)'s
  snake reinforcement-learning tutorial.

## License

[MIT](LICENSE)
