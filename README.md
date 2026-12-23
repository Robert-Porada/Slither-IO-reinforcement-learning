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
  <sub>The trained agent (yellow) against three bots (red), at half speed. A bot that runs into the agent's body dies and turns into a trail of orbs.</sub>
</p>

Nobody showed the agent how to play. It sees 106 numbers describing what is around its head, picks
one of six moves, and gets points for eating orbs and killing bots and a penalty for dying. With
enough practice it started to hunt: it wraps around a bot until the bot runs into its body, then eats
the orbs the dead bot leaves behind.

This README follows the whole path to that agent: a first attempt with a Deep Q-Network that never
learned, two hand-written players used as a yardstick, and a series of PPO experiments that each
changed one thing.

<p align="center">
<a href="#what-this-is">The game</a> ·
<a href="#how-the-agents-are-trained-and-scored">Training and scoring</a> ·
<a href="#from-random-to-hunter-how-the-agent-got-here">From random to hunter</a> ·
<a href="#what-held-learning-back-and-what-fixed-it">What held learning back</a> ·
<a href="#play-with-the-agents">Play with the agents</a> ·
<a href="#how-the-best-agent-works">How it works</a>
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
  2 per frame while boosting, and refills with every orb. More energy means a longer snake.
  You die if your head touches a bot's body, if you hit a wall, or if you run out of energy. A bot dies if
  its head touches *your* body; you get +100 energy and its body turns into orbs.
- **The reinforcement learning** (`src/slither/rl/`). Agents that learn to play from the game alone:
  first a Deep Q-Network, which never really learned, then an egocentric observation and a PPO agent
  written from scratch in PyTorch, which produced the agents shown here.

Training and evaluation run headless, and the game code never imports anything from `rl/`. The in-game menu
(`src/slither/app/`) puts the agents back into the game with you.

## How the agents are trained and scored

- **A game.** The agent controls one snake on the walled map, with three bots. A game ends when the
  snake dies or when it reaches **6000 frames (50 seconds)**, whichever comes first. The cap keeps games
  comparable; a snake still alive at the cap has **survived** the game.
- **Starvation.** Energy drains every frame, so a snake that stops eating dies. A new snake has
  100 energy, which lasts 100 frames, less than a second: it has to find food immediately.
- **Moves.** The PPO agents choose every 4 frames (30 times per second) between 6 actions: turn left,
  turn right or go straight, each with or without boost. The DQN agents chose every frame.
- **Reward.** What the agent learns to maximise. For the PPO agents: +1 per orb, +5 per bot killed,
  and a penalty for dying (−10 at first, −50 from E3b on). Nothing else: no points for
  staying alive and no penalty for hunger.
- **Discount factor γ.** How much the agent cares about rewards that come later. With γ = 0.99 a
  reward about 3 seconds ahead still counts noticeably; with γ = 0.995, about 7 seconds.
- **Training.** 10 games run in parallel on a laptop CPU. One experiment is 10 million frames, about
  23 hours of game time, which takes about 22 minutes. The best agent trained for 30 million.
- **Scoring.** After training, every agent plays the same 100 test games on maps it never saw, always
  picking its most likely move. The table reports, per game: **orbs** eaten, bots **killed**, and how
  often it **survives** to the 50-second cap.

## From random to hunter: how the agent got here

Each row is one step of the project. The left side has the numbers and what changed. The clip on the
right is a **typical** test game, the one whose score is closest to that agent's median (the last row is
the exception). The text underneath says what the step achieved and what came next. Clips play at
half speed.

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
Without food a snake starves in under a second, and eight in ten random games end that way. The rest
end in a wall or a bot.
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
<li>the learning update now uses the move that was actually taken, with detached targets and a corrected loss;</li>
<li>6 plain actions (3 turns × boost on/off) instead of the split output;</li>
<li>a richer input: 14 numbers, with the heading given as sine and cosine, stacked over the last 2 frames;</li>
<li>stabilisers: a target network, Double DQN, gradient clipping, soft target updates, a large replay buffer and a learning step after every move;</li>
<li>reward variants: change in energy, and a bonus for moving towards food.</li>
</ul>
Together they bought about two orbs. The reasons (details <a href="#what-held-learning-back-and-what-fixed-it">below</a>)
were outside the learner's settings: the input described food poorly, 120 decisions per second made it
hard to tell which move earned a reward, and the reward was mostly hunger. <b>Decision: start over.</b>
First, measure what hand-written players can do, then rebuild the input and the learner.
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
Almost 30 times the best DQN, with one line of logic. It ignores enemies, so 88% of its games end
head-first in a bot. This became the first bar: <b>a learned agent must beat 64 orbs</b>.
</td></tr>

<tr>
<td>
<h3>4 · Potential-field heuristic</h3>
<b>200.3</b> orbs · <b>3.1</b> kills · survives <b>79%</b><br><br>
Hand-tuned: every orb pulls the snake towards it, enemy bodies and walls push it away, and the snake
steers along the sum. It reads the full game state.
</td>
<td align="center"><img src="docs/media/potential.gif" width="420" alt="Potential-field heuristic"></td>
</tr>
<tr><td colspan="2">
A strong, careful player and the real target: <b>beat 200 orbs</b>, and ideally kill twice as often
(6 per game). Two more measurements shaped the PPO setup. A hand-written player that sees <i>only</i>
the new 106-number input scored 167 orbs, so that input carries enough to play well. And deciding
every 4 frames instead of every frame costs a good player almost nothing (200 vs 207 orbs).
</td></tr>

<tr>
<td>
<h3>5 · PPO E2: the kamikaze</h3>
<b>219.0</b> orbs · <b>3.7</b> kills · survives <b>19%</b><br><br>
Everything around the learner was rebuilt:
<ul>
<li>an egocentric input: 106 numbers measured from the head, in the direction it faces;</li>
<li>one decision per 4 frames;</li>
<li>a reward for events only: +1 orb, +5 kill, −10 death;</li>
<li>PPO written from scratch, 10 parallel games, 10M frames.</li>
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
has more time to eat. Retrained on two more seeds, this recipe averages <b>273 ± 28 orbs and 63%
survival</b>, and every seed beats the heuristic, so the first seed was a lucky one. This became the
final recipe.
</td></tr>

<tr>
<td>
<h3>★ 8 · PPO E5: the hunter</h3>
<b>323.8</b> orbs · <b>10.0</b> kills · survives <b>59%</b><br><br>
One change: the E3b recipe trained 3× longer, 30M frames. The checkpoint at 24M frames was picked on
validation games.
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
</table>

## What held learning back, and what fixed it

**Why the DQN never learned.** From one run to the next its value estimates either exploded (to about
2000) or collapsed to zero, while the score stayed at 1–3 orbs. The stabilisers (target network,
Double DQN, gradient clipping, soft updates) brought the values under control but did not move the
score. The causes were in what the learner was given:

- **The input.** Directions were in world coordinates, not relative to the snake. Orbs came without
  distances, and a sign error shifted orb positions by a full orb size. A later 12-ray "vision" missed
  about 80% of orbs, which fell between the rays.
- **The decision rate.** At 120 decisions per second, an orb eaten now is the result of choices made
  hundreds of steps earlier, too long a chain to assign credit along.
- **The reward.** Rewarding the change in energy meant that hunger (−1 every frame) drowned out
  everything else. A bonus for getting closer to food taught the snake to circle around orbs instead
  of eating them.
- **The experiments.** A/B tests ran on a single seed, and the "best" model was saved by energy rather
  than by test score.

<p align="center"><img src="docs/media/dqn_training.png" width="860" alt="DQN training curves"></p>

**What the restart did differently**

- An **egocentric input**: everything relative to the snake's head and heading, with distances and
  sizes.
- **One decision per 4 frames.**
- A **reward for events only**: orbs, kills, death. No hunger term.
- **PPO** trained on 10 games in parallel.
- **A fixed test protocol and hand-written baselines before any learning**, so every change was judged
  against the same yardstick.

From there, the PPO runs changed one thing at a time:

- **E2 → E3a → E3b.** E2 noticed danger and drove into it anyway. A longer horizon and a costlier
  death changed what it valued, and survival went from 19% to 69%.
- **E4, E6.** The two remaining reward levers each had a price: the kill bonus traded lives for kills,
  and the bigger death penalty made the agent passive without saving lives.
- **E5.** Training 3× longer on the E3b recipe gave the most orbs and kills of any agent.
- **Picking checkpoints.** Validation uses 30 games, which is noisy. In 5 of the 7 runs of 10M
  frames, the final checkpoint tested better than the one picked on validation (one was a tie); for
  E4 and E5 it was the other way round. Final numbers always come from the 100-game test.
- **Seeds.** E3b scored 298 on seed 0, but 279 and 243 on seeds 1 and 2.

<p align="center"><img src="docs/media/learning_curves.png" width="860" alt="Validation score and survival during PPO training"></p>

<p align="center">
<img src="docs/media/test_scores.png" width="430" alt="Test score of every agent">
<img src="docs/media/death_causes.png" width="430" alt="How each agent's games ended">
</p>

Making training fast enough to iterate took a large share of the work. Caching textures made the
simulation 2.3–6× faster. A profiling pass on the game loop added another 1.85×, for 10M frames in about
22 minutes on a laptop CPU. Neither change touched the game mechanics, which a recorded-trajectory test
checks frame by frame.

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

<p align="center"><img src="docs/media/observation.gif" width="640" alt="What the PPO agent observes, explained step by step"></p>

The clip pauses the game and builds up E5's input one part at a time, then plays on at quarter speed.
The **O** key shows the same overlay in the game.

| | PPO E5 |
|---|---|
| **Observation** (106 numbers, all relative to the head and heading) | own energy and length, whether it boosted; food in 16 sectors (nearest + total value); 5 nearest orbs (direction, distance, size); danger in 16 sectors (gap to the nearest enemy body segment); 16 wall rays; 3 nearest enemy heads (direction, distance, heading, speed). Enemies are described by their motion, not by the bots' target, so the agent learns about enemies in general rather than about this particular bot |
| **Actions** | 6: left / right / straight, each with or without boost; one decision per 4 frames |
| **Reward** | +1 per orb, +5 per kill, −50 for dying, nothing else (no hunger penalty) |
| **Learner** | PPO with GAE, written from scratch in PyTorch (`src/slither/rl/ppo.py`): separate 256×256 tanh actor and critic, γ 0.995, λ 0.95, clip 0.2, 10 parallel games, 512 steps per update, 6 epochs, learning rate 3·10⁻⁴ annealed, reward normalisation |
| **Training** | 24M frames (about 55 hours of game time) on a laptop CPU |

The earlier agents used other inputs: DQN v1 saw 9 numbers (heading, nearest orb, nearest enemy
segment, 4 wall distances), and DQN v2 saw 14 numbers stacked over 2 frames. Every agent in
`src/slither/rl/zoo.py` can be picked in the menu.

## How results are measured

- **One protocol for everything.** 100 games on seeds 10000–10099, which no agent saw in training,
  described [above](#how-the-agents-are-trained-and-scored). Reported: mean orbs with a 95% bootstrap
  confidence interval, kills, the share of games survived to the cap, and how each game ended.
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
  79%. Most remaining deaths are collisions with bots, and both reward levers are used up. The
  next step is perception: more than 3 enemies, and the shape of their bodies rather than the nearest
  segment per direction.
- **Head-on collisions are hard to predict.** When two heads meet, sometimes both snakes die,
  sometimes only one, and which one is hard to tell from the screen. It comes from how the game checks
  collisions (box-shaped hitboxes, snakes and bots tested one after another), and it is hard to learn.
  Fixing it would change the game every agent here was trained and measured on, so it stays as it is.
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
models/          ppo_E2 … ppo_E6 (.pt) and the DQN models (.pth)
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

# record a clip (half speed by default)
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
