"""Diagnostyka śmierci od wrogów: czy agent WIDZIAŁ zagrożenie i jak reagował.

Dla epizodów zakończonych śmiercią od wroga wypisuje przebieg maksymalnego zagrożenia
w sektorach przednich (±45°) i akcje w ostatnich 8 decyzjach; opcjonalnie zapisuje zrzuty
ekranu z ostatnich decyzji przed śmiercią.

    python scripts/diagnose_deaths.py --model internal_docs/experiments/runs/E2/last.pt --shots-dir <katalog>
"""

import argparse
import os
import sys
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from slither.rl.evaluation import EVAL_SEED_BASE
from slither.rl.gym_env import SlitherGymEnv
from slither.rl.observation import N_SECTORS, obs_slices
from slither.rl.ppo import load_policy

FRONT = [N_SECTORS - 2, N_SECTORS - 1, 0, 1, 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--shots-dir", help="zapisz zrzuty 3 ostatnich decyzji (max 6 epizodów)")
    args = ap.parse_args()

    sl = obs_slices()
    policy = load_policy(args.model)
    env = SlitherGymEnv()
    rows, shots = [], 0
    for seed in range(EVAL_SEED_BASE, EVAL_SEED_BASE + args.episodes):
        obs, _ = env.reset(seed=seed)
        hist, frames = deque(maxlen=8), deque(maxlen=3)
        while True:
            a = policy(obs, env)
            hist.append((obs[sl["danger"]].copy(), a))
            if args.shots_dir and shots < 6:
                frames.append(env.game.capture_frame())
            obs, _, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
        ep = info["episode"]
        if ep["death_cause"] != "enemy":
            continue
        front = [round(float(d[FRONT].max()), 2) for d, _ in hist]
        rows.append({"seed": seed, "front": front, "actions": [a for _, a in hist], "frames": ep["frames"]})
        if args.shots_dir and shots < 6:
            Path(args.shots_dir).mkdir(parents=True, exist_ok=True)
            for k, fr in enumerate(frames):
                surf = pygame.surfarray.make_surface(fr.transpose(1, 0, 2))
                pygame.image.save(surf, str(Path(args.shots_dir) / f"seed{seed}_t-{len(frames) - k}.png"))
            shots += 1

    print(f"Śmierci od wroga: {len(rows)}/{args.episodes}")
    for r in rows[:12]:
        print(r["seed"], "klatki", r["frames"], "zagrożenie z przodu", r["front"], "akcje", r["actions"])
    if rows:
        last = np.array([r["front"][-1] for r in rows])
        before = np.array([r["front"][-4] for r in rows if len(r["front"]) >= 4])
        acts = Counter(a for r in rows for a in r["actions"][-3:])
        boost = sum(v for k, v in acts.items() if k >= 3) / sum(acts.values())
        print(f"zagrożenie z przodu: 4 decyzje przed = {before.mean():.2f}, ostatnia = {last.mean():.2f}; "
              f"boost w ostatnich 3 decyzjach: {100 * boost:.0f}%")


if __name__ == "__main__":
    main()
