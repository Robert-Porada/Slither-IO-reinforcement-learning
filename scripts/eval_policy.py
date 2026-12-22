"""Ewaluacja polityki (heurystyka albo checkpoint PPO) wspólnym protokołem.

Przykłady:
    python scripts/eval_policy.py --policy greedy
    python scripts/eval_policy.py --policy ppo --model internal_docs/experiments/runs/E2/best.pt
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.rl.evaluation import EVAL_SEED_BASE, format_summary, run_episodes, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="random | greedy | potential | obs_only | ppo")
    ap.add_argument("--model", help="checkpoint PPO (.pt) — wymagany dla --policy ppo")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=EVAL_SEED_BASE)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", help="zapisz podsumowanie + epizody do pliku JSON")
    args = ap.parse_args()

    spec = ("ppo", args.model) if args.policy == "ppo" else ("heuristic", args.policy)
    episodes = run_episodes(
        spec, args.episodes, args.seed_base, args.workers,
        frame_skip=args.frame_skip, max_frames=args.max_frames,
    )
    summary = summarize(episodes, args.max_frames)
    name = f"{args.policy} (k={args.frame_skip})"
    print(format_summary(name, summary))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = {"policy": args.policy, "model": args.model, "args": vars(args),
                   "summary": summary, "episodes": episodes}
        Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
