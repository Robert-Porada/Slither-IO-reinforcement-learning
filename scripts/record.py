"""Nagrywa epizody polityki do MP4 (jedna klatka na decyzję: przy k=4 i 30 FPS = czas rzeczywisty).

Przykłady:
    python scripts/record.py --policy ppo --model internal_docs/experiments/runs/E2/best.pt --seeds 10000 10001
    python scripts/record.py --policy potential --seeds 10000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.rl.evaluation import make_policy
from slither.rl.gym_env import SlitherGymEnv
from slither.rl.recording import EpisodeRecorder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[10000])
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--out-dir", help="domyślnie katalog modelu / recordings")
    ap.add_argument("--downscale", type=int, default=2)
    args = ap.parse_args()

    spec = ("ppo", args.model) if args.policy == "ppo" else ("heuristic", args.policy)
    policy = make_policy(spec)
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.model).parent / "recordings" if args.model else Path("internal_docs/experiments/recordings")
    )
    env = SlitherGymEnv(frame_skip=args.frame_skip, max_frames=args.max_frames)
    for seed in args.seeds:
        obs, _ = env.reset(seed=seed)
        name = Path(args.model).stem if args.model else args.policy
        path = out_dir / f"{name}_seed{seed}.mp4"
        rec = EpisodeRecorder(path, fps=120 // args.frame_skip, downscale=args.downscale)
        while True:
            rec.add_frame(env.game.capture_frame())
            obs, _, terminated, truncated, info = env.step(policy(obs, env))
            if terminated or truncated:
                break
        rec.close()
        ep = info["episode"]
        print(f"{path}: orby {ep['orbs']}, kills {ep['kills']}, klatki {ep['frames']}, koniec: {ep['death_cause']}")
    env.close()


if __name__ == "__main__":
    main()
