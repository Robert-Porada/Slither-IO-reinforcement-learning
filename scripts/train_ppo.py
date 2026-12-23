"""Trening agenta PPO (własna implementacja) na równoległych środowiskach Slither.

Wszystko z runu ląduje w internal_docs/experiments/runs/<run-id>/:
  config.json      — pełna konfiguracja (PPO, nagroda, env, seed, commit)
  train_log.csv    — statystyki per aktualizacja PPO
  episodes.csv     — każdy zakończony epizod treningowy
  eval_log.csv     — okresowa walidacja (deterministyczna, seedy 20000+, rozłączne z testem)
  best.pt / last.pt / ckpt_<frames>.pt

Przykład:
    python scripts/train_ppo.py --run-id E2 --total-frames 10000000
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slither.paths import PROJECT_ROOT
from slither.rl.evaluation import run_episodes, summarize
from slither.rl.gym_env import N_ACTIONS, RewardConfig
from slither.rl.observation import OBS_SIZE
from slither.rl.ppo import PPOConfig, save_checkpoint, train
from slither.rl.vec_env import SubprocVecEnv

RUNS_DIR = PROJECT_ROOT / "internal_docs" / "experiments" / "runs"
VAL_SEED_BASE = 20000
EPISODE_FIELDS = ["steps", "return", "orbs", "kills", "frames", "length", "energy", "death_cause"]


class CsvLog:
    def __init__(self, path, fields):
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        self.w.writeheader()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--notes", default="", help="hipoteza / opis runu (trafia do config.json)")
    ap.add_argument("--total-frames", type=float, default=10e6, help="klatki gry łącznie (= decyzje × frame_skip)")
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--r-orb", type=float, default=1.0)
    ap.add_argument("--r-kill", type=float, default=5.0)
    ap.add_argument("--r-death", type=float, default=-10.0)
    ap.add_argument("--r-hunger", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--n-epochs", type=int, default=6)
    ap.add_argument("--no-reward-norm", action="store_true")
    ap.add_argument("--eval-every-frames", type=float, default=2e6)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--print-every", type=int, default=5, help="co ile aktualizacji wypisać postęp")
    args = ap.parse_args()

    run_dir = RUNS_DIR / args.run_id
    if run_dir.exists() and any(run_dir.glob("*.pt")):
        sys.exit(f"Run {run_dir} już istnieje — wybierz inny --run-id.")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # zmierzone: przy 10 workerach 1 wątek > 2 (7.3k vs 5.5k kl/s)

    cfg = PPOConfig(
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
        learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef, normalize_reward=not args.no_reward_norm,
    )
    reward = RewardConfig(orb=args.r_orb, kill=args.r_kill, death=args.r_death, hunger=args.r_hunger)
    env_kwargs = {"frame_skip": args.frame_skip, "max_frames": args.max_frames, "reward": reward}
    total_steps = int(args.total_frames / args.frame_skip)
    config = {
        "run_id": args.run_id, "notes": args.notes, "args": vars(args), "ppo": cfg.to_dict(),
        "reward": reward.to_dict(), "obs_size": OBS_SIZE, "n_actions": N_ACTIONS,
        "total_steps": total_steps, "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    train_log = CsvLog(run_dir / "train_log.csv", [
        "update", "steps", "frames", "elapsed", "sps", "lr", "pg_loss", "v_loss", "entropy",
        "approx_kl", "clip_frac", "explained_var", "n_episodes", "ep_orbs", "ep_return",
        "ep_kills", "ep_frames", "death_starvation", "death_wall", "death_enemy", "truncated",
    ])
    ep_log = CsvLog(run_dir / "episodes.csv", EPISODE_FIELDS)
    eval_log = CsvLog(run_dir / "eval_log.csv", [
        "steps", "frames", "orbs_mean", "orbs_lo", "orbs_hi", "orbs_iqm", "kills_mean",
        "survival_rate", "frames_mean", "death_causes",
    ])

    state = {"best": -1.0, "next_eval": args.eval_every_frames, "recent": []}

    def evaluate(model, steps, tag):
        ckpt = run_dir / f"ckpt_{tag}.pt"
        save_checkpoint(ckpt, model, OBS_SIZE, N_ACTIONS, cfg, {"steps": steps})
        eps = run_episodes(("ppo", str(ckpt)), args.eval_episodes, VAL_SEED_BASE, args.n_envs,
                           frame_skip=args.frame_skip, max_frames=args.max_frames, reward=reward)
        s = summarize(eps, args.max_frames)
        eval_log.write({
            "steps": steps, "frames": steps * args.frame_skip, "orbs_mean": s["orbs_mean"],
            "orbs_lo": s["orbs_ci95"][0], "orbs_hi": s["orbs_ci95"][1], "orbs_iqm": s["orbs_iqm"],
            "kills_mean": s["kills_mean"], "survival_rate": s["survival_rate"],
            "frames_mean": s["frames_mean"], "death_causes": json.dumps(s["death_causes"]),
        })
        mark = ""
        if s["orbs_mean"] > state["best"]:
            state["best"] = s["orbs_mean"]
            save_checkpoint(run_dir / "best.pt", model, OBS_SIZE, N_ACTIONS, cfg,
                            {"steps": steps, "val": s})
            mark = "  <- best"
        print(f"[val {tag}] orby/ep {s['orbs_mean']:.1f} [{s['orbs_ci95'][0]:.1f}, {s['orbs_ci95'][1]:.1f}] "
              f"kills {s['kills_mean']:.2f} przeżycie {100 * s['survival_rate']:.0f}% "
              f"{s['death_causes']}{mark}", flush=True)

    def on_update(model, info):
        st, episodes = info["stats"], info["episodes"]
        steps = st["steps"]
        for e in episodes:
            ep_log.write({"steps": steps, **e})
        n = len(episodes)

        def mean(k):
            return sum(e[k] for e in episodes) / n if n else float("nan")

        def frac(cause):
            return sum(e["death_cause"] == cause for e in episodes) / n if n else float("nan")

        row = {**st, "frames": steps * args.frame_skip, "n_episodes": n, "ep_orbs": mean("orbs"),
               "ep_return": mean("return"), "ep_kills": mean("kills"), "ep_frames": mean("frames"),
               "death_starvation": frac("starvation"), "death_wall": frac("wall"),
               "death_enemy": frac("enemy"), "truncated": frac("truncated")}
        train_log.write(row)
        state["recent"] = (state["recent"] + episodes)[-100:]
        if st["update"] % args.print_every == 0:
            r = state["recent"]
            rm = (lambda k: sum(e[k] for e in r) / len(r)) if r else (lambda k: float("nan"))
            starve = sum(e["death_cause"] == "starvation" for e in r) / max(len(r), 1)
            print(f"[{row['frames'] / 1e6:6.2f}M kl.] {st['sps'] * args.frame_skip:6.0f} kl/s | "
                  f"ostatnie {len(r)} ep: orby {rm('orbs'):6.1f} kills {rm('kills'):4.2f} "
                  f"klatki {rm('frames'):6.0f} głód {100 * starve:3.0f}% | "
                  f"H {st['entropy']:.2f} kl {st['approx_kl']:.4f} ev {st['explained_var']:.2f}", flush=True)
        if steps * args.frame_skip >= state["next_eval"]:
            state["next_eval"] += args.eval_every_frames
            evaluate(model, steps, f"{steps * args.frame_skip / 1e6:05.1f}M")
        return False

    vec = SubprocVecEnv(args.n_envs, seed_base=1_000_000 * (args.seed + 1), env_kwargs=env_kwargs)
    try:
        model = train(vec, OBS_SIZE, N_ACTIONS, cfg, total_steps, on_update=on_update, seed=args.seed)
    except KeyboardInterrupt:
        print("Przerwano — zapisuję stan.")
        model = None
    finally:
        vec.close()
    if model is not None:
        save_checkpoint(run_dir / "last.pt", model, OBS_SIZE, N_ACTIONS, cfg, {"steps": total_steps})
        evaluate(model, total_steps, "final")
    config["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    config["best_val_orbs"] = state["best"]
    (run_dir / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(f"Gotowe. Najlepsza walidacja: {state['best']:.1f} orbów/ep. Katalog: {run_dir}")


if __name__ == "__main__":
    main()
