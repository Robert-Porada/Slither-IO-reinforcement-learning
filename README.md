<h1 align="center">Slither RL</h1>

<p align="center">
A slither.io-style snake game written in Python, and reinforcement-learning agents that learned to play it from scratch.
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="pygame" src="https://img.shields.io/badge/pygame-2.6-2E7D32">
  <img alt="PPO written from scratch" src="https://img.shields.io/badge/RL-PPO%20from%20scratch-6A1B9A">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
</p>

<p align="center">
  <img src="docs/media/ppo_E5.gif" width="640" alt="The trained agent (yellow) wrapping around red bots, which run into its body and turn into orbs">
  <br>
  <sub>The trained agent (yellow) against three bots (red), at 40% speed. A bot that runs into the agent's body dies and turns into a trail of orbs.</sub>
</p>

Nobody showed the agent how to play. It sees 106 numbers describing what is around its head, picks
one of six moves, and gets points for eating orbs and killing bots and a penalty for dying. With
enough practice it started to hunt: it wraps around a bot until the bot runs into its body, then eats
the orbs the dead bot leaves behind.

This README follows the whole path to that agent: a first attempt with a Deep Q-Network that never
learned, two hand-written players used as a yardstick, and a series of experiments with a second
algorithm, PPO, each changing one thing.

<p align="center">
<a href="#what-this-is">The game</a> ·
<a href="#how-the-agents-are-trained-and-scored">Training and scoring</a> ·
<a href="#from-random-to-hunter-how-the-agent-got-here">From random to hunter</a> ·
<a href="#why-the-first-dqn-never-learned">Why the first DQN failed</a> ·
<a href="#play-with-the-agents">Play with the agents</a> ·
<a href="#how-the-best-agent-works">How it works</a>
</p>

```bash
pip install -r requirements.txt
python scripts/play.py        # menu: play, watch the agents, play against them, agents vs agents
```

## What this is

The repository has two parts:

- **The game.** A pygame clone of slither.io in a walled arena. You steer a snake (left / right /
  boost), eat orbs, and avoid three bot snakes that chase the nearest orb. Energy is your score and
  your life: it starts at 100, drains by 1 every frame (120 frames per second) and by 2 while
  boosting, and refills with every orb, so a new snake starves in under a second if it finds no food.
  More energy means a longer snake. You die if your head touches a bot's body, if you hit a wall, or
  if you run out of energy. A bot dies if its head touches *your* body; you get +100 energy and its
  body turns into orbs.
- **The reinforcement learning.** Agents that learn to play from the game alone: first a Deep
  Q-Network (DQN), which never really learned in its original setup, then PPO (Proximal Policy Optimization), written from
  scratch in PyTorch, which produced the agents shown here. PPO learns which move to make directly and
  limits how far each training update can change that choice, which keeps learning stable.

The two are kept separate. Training runs the game without a window, much faster than real time, and
an in-game menu puts the trained agents back on screen, where you can watch them or play against them.

## How the agents are trained and scored

- **A game.** The agent controls one snake on the walled map, with three bots. A game ends when the
  snake dies or when it reaches **6000 frames (50 seconds)**, whichever comes first. A snake still
  alive at the cap has **survived** the game.
- **Moves.** The PPO agents choose every 4 frames (30 times per second) between 6 actions: turn left,
  turn right or go straight, each with or without boost. The first DQN agents chose every frame.
- **Reward.** What the agent learns to maximise. For the PPO agents: +1 per orb, +5 per bot killed,
  and a penalty for dying (−10 at first, −50 from E3b on). Nothing else: no points for staying alive
  and no penalty for hunger.
- **Discount factor γ.** How much the agent cares about rewards that come later. With γ = 0.99 a
  reward about 3 seconds ahead still counts noticeably; with γ = 0.995, about 7 seconds.
- **Training.** 10 games run in parallel on a laptop CPU. One experiment is 10 million frames, about
  23 hours of game time, which takes about 22 minutes. Every million frames the agent is saved and
  plays 30 **validation games** on maps kept aside for this.
- **Scoring.** After training, every agent plays the same **100 test games** on maps it never saw,
  always picking its most likely move. The table below reports, per game: **orbs** eaten, bots
  **killed**, and how often it **survives** to the 50-second cap.

## From random to hunter: how the agent got here

Each row is one step of the project. The left side has the numbers and what changed. The clip on the
right is a **typical** test game, the one whose score is closest to that agent's median (the last row is
the exception). The text underneath says what the step achieved and what came next. Clips play at
40% speed.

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
Eight in ten random games end in starvation, the rest in a wall or a bot.
</td></tr>

<tr>
<td>
<h3>1 · DQN v1</h3>
<b>0.4</b> orbs · <b>0</b> kills · survives <b>0%</b><br><br>
The first agent: a Deep Q-Network, a neural network that scores each possible move. Its input was
9 hand-picked numbers (heading, the nearest orb, the nearest enemy segment and 4 wall distances), and
it chose one of 3 turns plus a separate boost switch every frame.
</td>
<td align="center"><img src="docs/media/dqn_v1.gif" width="420" alt="DQN v1 agent"></td>
</tr>
<tr><td colspan="2">
It turns on the spot and starves in every game. Reworking its code and training became the next step.
</td></tr>

<tr>
<td>
<h3>2 · DQN v2</h3>
<b>2.3</b> orbs · <b>0.03</b> kills · survives <b>0%</b><br><br>
The same idea, rebuilt piece by piece over about 30 training runs.
</td>
<td align="center"><img src="docs/media/dqn_v2.gif" width="420" alt="DQN v2 agent"></td>
</tr>
<tr><td colspan="2">
What changed:
<ul>
<li>the learning update now credits the move that was actually taken;</li>
<li>6 plain actions (3 turns × boost on/off) instead of the split output;</li>
<li>a richer input: 14 numbers, with the heading given as sine and cosine, stacked over the last 2 frames;</li>
<li>the standard DQN stabilisers: a target network, Double DQN, gradient clipping and a large replay buffer, with a learning step after every move;</li>
<li>reward variants: change in energy, and a bonus for moving towards food.</li>
</ul>
Together they bought about two orbs; <a href="#why-the-first-dqn-never-learned">below</a> is why so little.
<b>Decision: start over.</b> First, measure what hand-written players can do, then rebuild the input,
the reward and the learning algorithm.
</td></tr>

<tr>
<td>
<h3>3 · Greedy heuristic</h3>
<b>63.5</b> orbs · <b>1.2</b> kills · survives <b>3%</b><br><br>
Hand-written: always steer to the nearest orb. The three bots in the game follow this same rule.
</td>
<td align="center"><img src="docs/media/greedy.gif" width="420" alt="Greedy heuristic"></td>
</tr>
<tr><td colspan="2">
Almost 30 times DQN v2, with one line of logic. It ignores enemies, so 88% of its games end
head-first in a bot. This became the first bar: <b>a learned agent must beat 64 orbs</b>.
</td></tr>

<tr>
<td>
<h3>4 · Potential-field heuristic</h3>
<b>200.3</b> orbs · <b>3.1</b> kills · survives <b>79%</b><br><br>
Hand-tuned: every orb pulls the snake towards it, enemy bodies and walls push it away, and the snake
steers along the sum. It sees the whole map.
</td>
<td align="center"><img src="docs/media/potential.gif" width="420" alt="Potential-field heuristic"></td>
</tr>
<tr><td colspan="2">
A strong, careful player and the real target: <b>beat 200 orbs</b>, and ideally kill twice as often
(6 per game). Two more measurements shaped the next step. A hand-written player that sees <i>only</i>
the new 106-number input (described <a href="#how-the-best-agent-works">below</a>) scored 167 orbs,
so that input carries enough to play well. And deciding every 4 frames instead of every frame costs a
good player almost nothing (200 vs 207 orbs).
</td></tr>

<tr>
<td>
<h3>5 · PPO E2: the kamikaze</h3>
<b>219.0</b> orbs · <b>3.7</b> kills · survives <b>19%</b><br><br>
A new start:
<ul>
<li>a new input: 106 numbers measured from the snake's head, in the direction it faces;</li>
<li>one decision per 4 frames;</li>
<li>a reward for events only: +1 orb, +5 kill, −10 death;</li>
<li>a different learning algorithm, PPO, written from scratch; 10M frames.</li>
</ul>
</td>
<td align="center"><img src="docs/media/ppo_E2.gif" width="420" alt="PPO E2 agent"></td>
</tr>
<tr><td colspan="2">
It beat the heuristic on food at the first attempt, but only 19% of its games reach the 50-second cap.
Most end with its head in a bot. Replays of those deaths showed the danger signal rising for 8
decisions before each crash while the agent kept boosting 77% of the time. A death cost −10, the
price of about ten orbs, which an agent eating 200 orbs a game can afford.
</td></tr>

<tr>
<td>
<h3>6 · PPO E3a: look further ahead</h3>
<b>257.5</b> orbs · <b>4.1</b> kills · survives <b>43%</b><br><br>
One change: the discount factor γ from 0.99 to 0.995, which stretches the agent's horizon from about
3 to about 7 seconds of game time.
</td>
<td align="center"><img src="docs/media/ppo_E3a.gif" width="420" alt="PPO E3a agent"></td>
</tr>
<tr><td colspan="2">
Orbs +18%, survival from 19% to 43%, and more kills. With the longer horizon, a crash also costs the
orbs the agent would have eaten in the next few seconds, so risky moves score worse. More than half
the games still end early.
</td></tr>

<tr>
<td>
<h3>7 · PPO E3b: make death expensive</h3>
<b>298.4</b> orbs · <b>4.5</b> kills · survives <b>69%</b><br><br>
One change: the death penalty from −10 to −50, the price of about fifty orbs.
</td>
<td align="center"><img src="docs/media/ppo_E3b.gif" width="420" alt="PPO E3b agent"></td>
</tr>
<tr><td colspan="2">
Survival rose from 43% to 69%. Orbs (+16%) and kills rose with it, because a snake that lives longer
has more time to eat. Trained twice more from different random starts, this recipe averages <b>273 ±
28 orbs and 63% survival</b>, and every run beats the heuristic, so the first run was a lucky one.
This became the final recipe.
</td></tr>

<tr>
<td>
<h3>★ 8 · PPO E5: the hunter</h3>
<b>323.8</b> orbs · <b>10.0</b> kills · survives <b>59%</b><br><br>
One change: the E3b recipe trained 3× longer, 30M frames. The version saved at 24M frames did best in
validation games and is the one tested.
</td>
<td align="center"><img src="docs/media/ppo_E5.gif" width="420" alt="PPO E5 agent"></td>
</tr>
<tr><td colspan="2">
The reward stayed the same, yet with more training the agent started to hunt. Bots grow as they eat,
and a dead bot's body turns into orbs, so E5 wraps around bots, lets them run into its body and then
sweeps up the trail. It kills 2.2× more than E3b and 3.2× more than the heuristic, and eats the most
of any agent. Survival dropped from 69% to 59%, since hunting means more time next to bots.<br>
<sub>This clip is a strong game rather than a typical one (521 orbs, 27 kills), picked because the hunting is easy to follow.</sub>
</td></tr>
</table>

### Dead ends

Three experiments that looked sensible and did worse than the final recipe. All are kept because each one ruled out a direction.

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
Kills +34%, orbs −28%, survival from 69% to 43%. The bigger bonus made the agent take more risks
around bots. E5 later got more kills without any bonus, from longer training alone.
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
Survival stayed where it was (68% vs 69%), while orbs fell 13% and kills 39%: the agent became
passive. At −50 the penalty had already done what it could. The remaining deaths call for better
perception, not a bigger penalty.
</td></tr>

<tr>
<td>
<h3>DQN with the PPO setup: bloodthirsty</h3>
<b>60.5</b> orbs · <b>10.8</b> kills · survives <b>0%</b><br><br>
The algorithm of rows 1–2, written anew and given everything PPO got in row 5: the same input, moves,
decision rate, reward and network. Tested at 10M frames.
</td>
<td align="center"><img src="docs/media/dqn_hunter.gif" width="420" alt="Bloodthirsty DQN agent"></td>
</tr>
<tr><td colspan="2">
With the PPO setup the DQN did learn. After 3M frames it matched the potential-field heuristic on
orbs (194 orbs and 68% survival in the test, against 200 and 79%). Then its estimates of how good
each move is kept growing, and it turned almost entirely to hunting. This is the purest hunting
strategy seen in the project: 72 kills per minute of play, against 15 for E5. About 80% of its orbs
come from the bots it kills, and it waits where new bots appear (see Limitations). It is far too
risky: no test game survives, and the average game lasts 9 seconds. There was a single run, stopped
at 12M frames.<br>
<sub>This clip is the start of the best validation game (378 orbs, 93 kills in 45 seconds), not a typical one.</sub>
</td></tr>
</table>

## Why the first DQN never learned

A DQN learns an estimate of how good each move is. From one training run to the next these estimates
either exploded (to about 2000) or collapsed to zero, while the score stayed at 1–3 orbs. The
stabilisers in row 2 brought the estimates under control but did not move the score. The causes lay
in what the network was given:

- **The input.** Directions were in map coordinates, not relative to the snake. Orbs came without
  distances, and a sign error shifted orb positions by a full orb size. A later version that looked
  along 12 rays missed about 80% of orbs, which fell between the rays.
- **The decision rate.** At 120 decisions per second, an orb eaten now is the result of choices made
  hundreds of steps earlier, too long a chain to tell which move earned the reward.
- **The reward.** Rewarding the change in energy meant that hunger (−1 every frame) drowned out
  everything else. A bonus for getting closer to food taught the snake to circle around orbs instead
  of eating them.
- **The experiments.** Comparisons rested on a single training run each, and the "best" model was
  kept by its energy during training rather than by a test.

<p align="center"><img src="docs/media/dqn_training.png" width="860" alt="DQN training curves"></p>

The PPO setup in row 5 answers each point: an input measured from the snake's head, with distances
and sizes; a decision every 4 frames; a reward for orbs, kills and death only; and a fixed test, with
hand-written baselines measured before any training. Given that same setup, a DQN did learn: it
reached the heuristic's score within 3M frames, then became the bloodthirsty hunter in Dead ends.

## PPO training and test results

<p align="center"><img src="docs/media/learning_curves.png" width="860" alt="Validation score and survival during PPO training"></p>

Validation games during training. E2 eats well but rarely survives. The longer horizon (E3a) and the
costlier death (E3b) raise survival. E5, the E3b recipe run for 30M frames, keeps raising its score
after 10M frames, while survival levels off.

<p align="center">
<img src="docs/media/test_scores.png" width="430" alt="Test score of every agent">
<img src="docs/media/death_causes.png" width="430" alt="How each agent's games ended">
</p>

The 100-game test for every agent: orbs per game (left) and how the games ended (right).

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

Every agent from the table can be picked. Each agent snake has its own colour and a name tag; you are
green, bots are red.

**Controls:** arrows or A / D to steer, Space to boost, Esc for the menu, P to pause, Tab to follow the next
snake, M for the whole map, O to show what the followed PPO agent sees, 1–3 for speed (when you are
not playing).

<p align="center"><img src="docs/media/agents_vs_agents.gif" width="640" alt="Agents vs agents: PPO E5, E4, E2 and the potential-field heuristic"></p>

When two controlled snakes meet, the bot rule applies both ways: your head in my body means you die,
I get +100 energy, and your body turns into orbs. The agents treat other snakes the way they treat bots.

## How the best agent works

<p align="center"><img src="docs/media/agent_network.gif" width="880" alt="What the PPO agent observes and how its network turns that into a move, explained step by step"></p>

The clip pauses the game and builds up E5's input one part at a time, then plays on at 20% speed. On
the right is the network that picks the move. Each input neuron lights up with its value, in the same
colours as the overlay; the rings are the 16 directions around the head and turn with the snake, so
food up and to the right of the head lights the neurons up and to the right. The signal then passes
through two hidden layers (20 of the 256 neurons in each are drawn) to the 6 moves, and the strongest
move is played. The **O** key shows the same overlay in the game.

| | PPO E5 |
|---|---|
| **Input** (106 numbers, all relative to the head and heading) | own energy and length, whether it boosted; food in 16 directions (nearest orb + total value); the 5 nearest orbs (direction, distance, size); danger in 16 directions (gap to the nearest enemy body); 16 wall distances; the 3 nearest enemy heads (direction, distance, heading, speed). Enemies are described by their motion, not by the bots' target, so the agent learns about enemies in general rather than about this particular bot |
| **Actions** | 6: left / right / straight, each with or without boost; one decision per 4 frames |
| **Reward** | +1 per orb, +5 per kill, −50 for dying, nothing else |
| **Learning algorithm** | PPO with GAE, written from scratch in PyTorch: two separate networks of 256×256 tanh units, one choosing moves (actor) and one estimating the score to come (critic); γ 0.995, λ 0.95, clip 0.2, 10 parallel games, 512 steps per update, 6 epochs, learning rate 3·10⁻⁴ decreasing to zero, reward normalisation |
| **Training** | 24M frames (about 55 hours of game time) |

## How results are measured

- **The same test for every agent**: 100 games on maps never used in training. Reported: mean orbs
  with a 95% confidence interval, kills, survival, and how each game ended.
- **Baselines first.** The greedy and potential-field players set the bar before any agent was trained.
- **One change per experiment**, each judged on the test. The full chain is in
  [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- **Repeat runs.** The final recipe was trained three times from different random starts (298, 279
  and 243 orbs); the E3b row quotes their average.
- **Validation is only a guide.** With 30 validation games the choice of saved version is noisy: in 5
  of the 7 runs of 10M frames, the final version did better on the test than the one validation
  picked (one tie). Every number in this README comes from the 100-game test.
- **The game was never changed to help the agent.** Training was made faster (caching textures:
  2.3–6×, then a profiling pass on the game loop: 1.85×) without changing how the game plays: recorded games were replayed and
  matched frame by frame. The menu's multi-snake version of the game was checked the same way
  against the training game.

```bash
python scripts/eval_policy.py --agent ppo_E5        # run the test for any agent
```

## Limitations and next steps

- **Survival tops out around 60–70%.** The target was 90%, and the potential-field heuristic reaches
  79%. Most remaining deaths are collisions with bots, and both reward levers are used up. The next
  step is perception: more than 3 enemies, and the shape of their bodies rather than the nearest part
  in each direction.
- **Head-on collisions are hard to predict.** When two heads meet, sometimes both snakes die,
  sometimes only one, and which one is hard to tell from the screen. It comes from how the game checks
  collisions (box-shaped hitboxes, snakes and bots tested one after another), and it is hard to learn.
  Fixing it would change the game every agent here was trained and measured on, so it stays as it is.
- **Bots always respawn in the same area.** A killed bot comes back as a short snake inside one fixed
  rectangle, about a fifth of the map. The bloodthirsty DQN (Dead ends) learned to wait there: it
  spends half its time in that area and makes two thirds of its kills there. Spawning bots anywhere
  would also change the game every agent was measured on, so it stays as well.
- **The agents only ever trained against simple bots.** Against each other (in the menu) they are
  playing a game they never saw. Training them against copies of themselves (self-play) is the natural
  next experiment.
- 3–6% of games still end in starvation, which deserves a closer look.

## Project layout

```
src/slither/
├── game/        the game engine (never imports rl/); arena.py = the same rules for several snakes
├── rl/          observation, gym-style environment, PPO, heuristics, evaluation, agent registry (zoo.py)
│   └── dqn/     the first approach (DQN), kept runnable
└── app/         the in-game menu
scripts/         play.py, train_ppo.py, eval_policy.py, plot_run.py, train_control.py, dqn/
models/          ppo_E2 … ppo_E6 (.pt) and the DQN models (.pth)
docs/            EXPERIMENTS.md, media/
```

<details>
<summary>Training and other commands</summary>

```bash
# train the final recipe (about 22 min per 10M frames on 10 CPU processes)
python scripts/train_ppo.py --run-id my_run --gamma 0.995 --r-death -50 --total-frames 30000000
python scripts/train_control.py pause    # free the CPU for a while, then: resume
python scripts/plot_run.py internal_docs/experiments/runs/my_run   # learning curves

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
