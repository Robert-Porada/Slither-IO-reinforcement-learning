"""Ewaluacja polityki (heurystyka albo checkpoint PPO) wspólnym protokołem.

Przykłady:
    python scripts/eval_policy.py --policy greedy
    python scripts/eval_policy.py --policy ppo --model models/ppo_E5.pt
    python scripts/eval_policy.py --agent dqn_v2        # dowolny agent z slither.rl.zoo (Arena)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.rl.evaluation import EVAL_SEED_BASE, format_summary, run_episodes, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="random | greedy | potential | obs_only | ppo")
    ap.add_argument("--agent", help="klucz agenta z slither.rl.zoo (zamiast --policy)")
    ap.add_argument("--model", help="checkpoint PPO (.pt) — wymagany dla --policy ppo")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=EVAL_SEED_BASE)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", help="zapisz podsumowanie + epizody do pliku JSON")
    args = ap.parse_args()

    if args.agent:
        spec = ("agent", args.agent)
    elif args.policy == "ppo":
        spec = ("ppo", args.model)
    else:
        spec = ("heuristic", args.policy)
    episodes = run_episodes(
        spec, args.episodes, args.seed_base, args.workers,
        frame_skip=args.frame_skip, max_frames=args.max_frames,
    )
    summary = summarize(episodes, args.max_frames)
    name = args.agent or f"{args.policy} (k={args.frame_skip})"
    print(format_summary(name, summary))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = {"policy": args.policy, "model": args.model, "args": vars(args),
                   "summary": summary, "episodes": episodes}
        Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
