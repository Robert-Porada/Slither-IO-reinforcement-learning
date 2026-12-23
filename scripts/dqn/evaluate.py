"""Ewaluacja zachłanna (ε=0) wytrenowanego modelu — bez uczenia, bez eksploracji.

Protokół sekcji F planu: czysta inferencja `model.eval()` na stałym ziarnie, agregacja
metryki PIERWOTNEJ (orby/epizod) plus stabilności (frames/epizod) i rozkładu przyczyn
śmierci. Nie patrzymy na `score` (= pasek energii w trybie delta, mylący).

UWAGA o kształcie: STATE_SIZE zależy od flag `SLITHER_*` czytanych przy imporcie
(`SLITHER_STATE_MODE`, `SLITHER_FRAME_STACK`) — model trzeba wczytywać z TYMI SAMYMI
flagami, z jakimi był trenowany. Dynamika gry (warunek śmierci) zależy od
`SLITHER_REWARD_MODE` (model energii) — ustaw ją tak jak w treningu, inaczej oceniasz
agenta w innym środowisku niż widział.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from slither.paths import MODELS_DIR
from slither.rl.dqn.agent import Agent
from slither.rl.dqn.environment import SlitherEnv, STATE_SIZE, STATE_MODE, REWARD_MODE, FRAME_STACK
from slither.rl.seeding import resolve_seed, seed_everything


def _iqm(xs):
    """Interquartile mean — średnia z 25.–75. percentyla (odporna na wartości skrajne)."""
    if not xs:
        return float("nan")
    a = np.sort(np.asarray(xs, dtype=float))
    lo, hi = np.percentile(a, 25), np.percentile(a, 75)
    mid = a[(a >= lo) & (a <= hi)]
    return float(mid.mean()) if len(mid) else float(a.mean())


def evaluate(model_path, episodes, headless=True, seed=None, max_steps_per_episode=2000):
    seed = seed_everything(resolve_seed(seed))
    print(f"[seed] Ziarno ewaluacji: {seed}")
    print(f"[flags] STATE_MODE={STATE_MODE} FRAME_STACK={FRAME_STACK} "
          f"REWARD_MODE={REWARD_MODE} STATE_SIZE={STATE_SIZE}")

    agent = Agent()
    agent.model.load(model_path)
    agent.model.eval()
    env = SlitherEnv(headless=headless, max_steps_per_episode=max_steps_per_episode)

    orbs_per_ep = []
    frames_per_ep = []
    death_counts = {}

    state = env.reset()
    finished = 0
    while finished < episodes:
        action = agent.get_action_from_model_only(state, agent.model)
        state, _reward, game_over, _score = env.step(action)

        if game_over or env.truncated:
            truncated_only = env.truncated and not game_over
            orbs_per_ep.append(env.orbs_eaten)
            frames_per_ep.append(env.episode_frames)
            cause = env.death_cause if game_over else ("truncated" if truncated_only else None)
            death_counts[cause] = death_counts.get(cause, 0) + 1

            finished += 1
            if finished % max(1, episodes // 20) == 0:
                print(f"  ep {finished}/{episodes}  orby/ep(do tej pory)={np.mean(orbs_per_ep):.3f}")
            state = env.reset()

    n = len(orbs_per_ep)
    orbs = np.asarray(orbs_per_ep, dtype=float)
    frames = np.asarray(frames_per_ep, dtype=float)
    print("\n" + "=" * 56)
    print(f"GREEDY EVAL — {n} epizodów, model: {Path(model_path).name}")
    print("=" * 56)
    print(f"orby/ep   : mean={orbs.mean():.3f}  IQM={_iqm(orbs_per_ep):.3f}  "
          f"median={np.median(orbs):.1f}  max={int(orbs.max())}  std={orbs.std():.3f}")
    print(f"frames/ep : mean={frames.mean():.1f}  median={np.median(frames):.0f}  "
          f"max={int(frames.max())}")
    print("przyczyny śmierci:")
    for cause, cnt in sorted(death_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {str(cause):12s} {cnt:5d}  ({100.0 * cnt / n:5.1f}%)")
    print("=" * 56)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ewaluacja zachłanna modelu Slither RL.")
    parser.add_argument(
        "--model",
        default=str(MODELS_DIR / "best_dqn_model.pth"),
        help="Ścieżka do pliku .pth z wagami modelu.",
    )
    parser.add_argument(
        "--episodes", type=int, default=1500,
        help="Liczba epizodów ewaluacyjnych (domyślnie 1500 = długość baseline runu).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Ziarno (układ mapy). Domyślnie 0 — to samo co treningowe, dla porównywalności.",
    )
    parser.add_argument(
        "--max-steps-per-episode", type=int, default=2000,
        help="Bezpiecznik time-limit (truncation). Domyślnie 2000 jak w treningu.",
    )
    parser.add_argument(
        "--windowed", action="store_true",
        help="Pokaż okno gry (domyślnie headless = bez okna, szybko).",
    )
    args = parser.parse_args()
    evaluate(
        model_path=args.model,
        episodes=args.episodes,
        headless=not args.windowed,
        seed=args.seed,
        max_steps_per_episode=args.max_steps_per_episode,
    )
