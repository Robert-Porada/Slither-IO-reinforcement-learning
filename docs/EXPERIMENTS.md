# Experiment log

The full chain of attempts behind the agents in this repository. Each entry follows the same shape:
**hypothesis → change → result → decision**. The README tells the story; this file has the numbers.

## Test protocol (used for every number below)

- 100 games on seeds 10000–10099 (never used in training), each capped at 6000 frames (50 s at 120 FPS).
- The agent plays deterministically (most likely action). PPO agents decide every 4 frames.
- Reported: mean orbs per game with a 95% bootstrap CI, IQM, kills per game, survival (share of games
  that reach the cap) and how games ended.
- `python scripts/eval_policy.py --agent <key>` reproduces any row (agents: `src/slither/rl/zoo.py`).

During training, 30 validation games on seeds 20000+ every 1M frames pick the `best` checkpoint.

## Phase 0: DQN

The original agent and a long series of fixes. "Orbs" here are per training game at the end of
training (2000-step games with exploration), so they are lower than test numbers.

| Step | Change | Orbs / game | Takeaway |
|---|---|---|---|
| v1 | original DQN: 9 features, hybrid 4-output action | — | starting point |
| fixes 1–6 | Bellman indexing, state representation, detached targets, loss, 6 discrete actions | ≈ random | implementation bugs had been hiding everything |
| runs 7–15 | target network, reward scaling, death metrics, heading-alignment shaping | 1.0–4.7 | different energy model, not comparable; walls and hunger dominate deaths |
| step 1 | 12 rays × 3 channels instead of features | 1.01 | rays 30° apart miss ~80% of orbs |
| step 6 | reward = change in energy | ~1.0 | reward drowned in hunger noise |
| step 7 | potential-based shaping towards orbs | ~1.0 | the snake circles around orbs |
| replay every step | minibatch every step instead of once per game | 1.46 (peak 1.77) | first real learning; Q-values explode |
| Double DQN + grad clip | | 1.17 | Q under control, policy degrades late |
| frame stack 2, LR 1e-3, 6000 games | | 1.65 (peaks 2.6) | oscillates |
| buffer 75k + soft target + γ 0.97 | | 1.07 | value collapse: small buffer and low γ hurt |
| big buffer + soft τ 0.005 + ε floor 0.10, 8000 games | | **1.97** | best and first stable DQN |

**Test protocol:** DQN v1 **0.4** orbs, DQN v2 (the last row) **2.3** orbs, both 0% survival
(they starve). Random play scores 1.6.

**Diagnosis that ended Phase 0.** The causes were outside the learner's settings:

1. the observation: world-frame angles, no distances to orbs, a sign error shifting orb
   positions by the orb's size, thin rays;
2. one decision per frame at 120 FPS;
3. a reward dominated by hunger;
4. A/B tests on a single seed;
5. checkpoints saved by energy rather than test score.

## Phase 1: PPO from scratch

### Preparation

Caching textures made the simulation 2.3–6× faster, with identical game behaviour (checked on the
seeded baselines).

### E0: baselines (before any learning)

| Player | Decisions | Orbs [95% CI] | IQM | Kills | Survival | Most games end by |
|---|---|---|---|---|---|---|
| random | every 4 frames | 1.6 [1.2, 2.0] | 0.7 | 0.00 | 0% | starvation 83% |
| greedy (nearest orb) | every 4 frames | 63.5 [49.8, 79.2] | 40.7 | 1.17 | 3% | enemy 88% |
| potential field | every 4 frames | 200.3 [182.6, 218.3] | 186.1 | 3.12 | 79% | survived 79% |
| observation-only heuristic | every 4 frames | 166.8 [154.0, 181.1] | 162.0 | — | 83% | survived 83% |
| greedy | every frame | 58.8 | 45.7 | — | 0% | enemy 90% |
| potential field | every frame | 207.5 | 195.7 | — | 86% | survived 86% |

**Decisions:**
- One decision per 4 frames costs a good player nothing (200 vs 207 orbs).
- Success levels for learned agents:
  - **L1**: more than 64 orbs.
  - **L2**: at least 200 orbs and at least 90% survival.
  - **L3**: more than 200 orbs and at least 6 kills (twice the heuristic).

### E1: observation and environment

**Hypothesis:** an egocentric observation is enough to play well. It is 106 numbers: food in 16
sectors, the 5 nearest orbs, danger in 16 sectors, 16 wall rays, and the 3 nearest enemy heads with
their heading and speed (no bot targets).

**Result:** a hand-written player that reads only this vector scores 166.8 orbs with 83% survival,
which is 2.6× greedy on the full game state. **Accepted.**

Throughput was 10 parallel games at about 11k frames/s with random actions. Building the observation
takes 7% of a step.

### PPO implementation

PPO with GAE, written from scratch (`src/slither/rl/ppo.py`). Unit tests checked the GAE computation,
one full update step against a reference, and CartPole solved (≥ 475). Defaults:

- separate 256×256 tanh actor and critic;
- 10 games × 512 steps per update, minibatch 1024, 6 epochs;
- learning rate 3·10⁻⁴ annealed, clip 0.2, entropy 0.01;
- reward normalisation.

### E2: first PPO agent, 10M frames

**Setup:** γ 0.99, reward +1 orb / +5 kill / −10 death.

**Result:** **219.0 [193.4, 244.3]** orbs, 3.70 kills, 19% survival (enemy 69%). L1 passed, and it beats
the heuristic on orbs.

**Diagnosis:** replays of the deaths showed that the danger signal rose for 8 decisions before each
crash, and the agent kept boosting 77% of the time. With death at −10, the risk was cheap.

**Decision:** change the values. First a longer horizon, then a costlier death.

### E3a: γ 0.99 → 0.995

**Result:** **257.5 [230.7, 286.4]**, 4.08 kills, 43% survival. Better on every metric: orbs +18%,
survival more than doubled. **Kept.**

### E3b: death −10 → −50 (with γ 0.995)

**Result:** **298.4 [276.1, 321.5]**, 4.54 kills, 69% survival. Orbs and kills rose together with
survival. **Final recipe.**

### E4: kill +5 → +15 (on top of E3b)

**Result:** 215.1 [189.0, 240.2], 6.07 kills, 43% survival. Kills +34%, orbs −28%, survival −26
points. **Rejected:** aggression bought with lives.

### Infrastructure: pause and a faster simulation

- `scripts/train_control.py pause|resume` suspends a running training to free the CPU.
- A profiling pass on the game loop made the simulation 1.85× faster without changing behaviour,
  checked by replaying recorded games frame by frame. 10M frames now take about 22 minutes.

### E5: the E3b recipe for 30M frames

**Result (best checkpoint at 24M frames, chosen on validation):** **323.8 [294.6, 351.8]**, IQM 337,
**10.03 kills**, 59% survival. **L3 passed; L2 not passed.**

The final checkpoint scored 275.7 orbs, 6.6 kills and 54% survival. Over training, kills rise steadily
and survival plateaus at 50–60%.

**Behaviour:** E5 hunts. It curls around bots, which grow as they eat, and sweeps up the orbs their
bodies turn into.

### E6: death −50 → −100

**Result:** 259.2 [237.1, 280.0], 2.78 kills, 68% survival. Survival unchanged, orbs −13%, kills −39%.
**Rejected:** the death-penalty lever is exhausted.

### E7: seed robustness of the E3b recipe

Final checkpoints, 10M frames each:

| Seed | Orbs [95% CI] | Kills | Survival |
|---|---|---|---|
| 0 (E3b) | 298.4 [276.1, 321.5] | 4.5 | 69% |
| 1 | 278.9 [256.7, 300.3] | ≈ 3.1 | 66% |
| 2 | 242.7 [219.3, 265.3] | ≈ 3.2 | 54% |

**Mean of the 3 seeds: 273 ± 28 orbs, 63% survival.** Every seed beats the heuristic on orbs. Seed 0
was on the lucky side.

In 5 of the 7 runs of 10M frames, the final checkpoint tested better than the validation-picked one
(one tie). 30 validation games are too few to select on.

### Side experiment: DQN with the PPO setup

The question: was the Phase 0 failure the algorithm or the setup? A Double DQN (Huber loss, 3-step
returns, soft target update, 1M replay buffer, ε 1 → 0.05 over 1.5M frames) got the PPO setup: the
106-number input, 6 moves, a decision every 4 frames, reward +1/+5/−50, γ 0.995, a 256×256 network and
10 parallel games. One run, planned for 15M frames.

- Validation rose to **204 orbs and 70% survival at 3M frames** (52 → 123 → 204), close to PPO E3b
  at the same point (219 orbs).
- Then it fell apart: 97 orbs at 5M, 45 at 11M, with survival near 0% and kills rising to 13 per game.
  The mean value estimate grew from 3.2 at 4M frames to 9.4 at 12M. Stopped at 12M frames.
- **3M checkpoint, test:** 194.1 [178.0, 211.2], ≈ 2.7 kills, 68% survival: level with the
  potential-field heuristic on orbs (200.3), below it on survival (79%).
- **10M checkpoint, test:** 60.5 [47.3, 75.4], 10.77 kills, 0% survival, 9 s per game on average.
  72 kills per minute of play against 15 for E5, the highest of any agent. About 80% of its orbs come
  from killed bots, and it spends half its time in the fixed area where bots respawn (a fifth of the
  map), where it makes two thirds of its kills.

**Not pursued further:** the Phase 0 failure came mostly from the setup. With the PPO setup the DQN
learns, but is unstable without further tuning, while PPO holds its level.

## Summary

| Agent | Orbs [95% CI] | Kills | Survival |
|---|---|---|---|
| DQN v1 | 0.4 [0.3, 0.5] | 0.00 | 0% |
| random | 1.6 [1.2, 2.0] | 0.00 | 0% |
| DQN v2 | 2.3 [1.7, 2.9] | 0.03 | 0% |
| greedy | 63.5 [49.8, 79.2] | 1.17 | 3% |
| potential field | 200.3 [182.6, 218.3] | 3.12 | 79% |
| PPO E2 | 219.0 [193.4, 244.3] | 3.70 | 19% |
| PPO E3a | 257.5 [230.7, 286.4] | 4.08 | 43% |
| PPO E3b (3 seeds: 273 ± 28) | 298.4 [276.1, 321.5] | 4.54 | 69% |
| PPO E4 | 215.1 [189.0, 240.2] | 6.07 | 43% |
| **PPO E5** | **323.8 [294.6, 351.8]** | **10.03** | 59% |
| PPO E6 | 259.2 [237.1, 280.0] | 2.78 | 68% |
| DQN, PPO setup, 3M | 194.1 [178.0, 211.2] | ≈ 2.7 | 68% |
| DQN, PPO setup, 10M | 60.5 [47.3, 75.4] | 10.77 | 0% |

L1 ✔ (every PPO agent), L3 ✔ (E5), L2 ✘ (best survival 69%, against a target of 90%).

**Note on kill counts.** The numbers above come from the arena evaluator, which counts every kill.
The training environment's counter missed two rare cases, so kills logged during training are
1–3% lower:

- a dead bot's replacement reused the dead bot's `id()`, so the kill was never registered (fixed);
- a freshly spawned bot died in the same frame it appeared.
