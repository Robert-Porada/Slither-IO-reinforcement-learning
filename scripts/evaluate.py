"""Ocena wytrenowanego modelu (bez uczenia)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.paths import MODELS_DIR
from slither.rl.agent import Agent
from slither.rl.environment import SlitherEnv
from slither.rl.plot_helper import plot


def play(model_path):
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    agent.model.load(model_path)
    env = SlitherEnv()
    state = env.reset()

    while True:
        final_move = agent.get_action_from_model_only(state, agent.model)
        state, reward, game_over, score = env.step(final_move)

        if game_over:
            state = env.reset()
            agent.number_of_games += 1
            if score > record:
                record = score
            print("Game", agent.number_of_games, "Score", score, "Record:", record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.number_of_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ocena wytrenowanego modelu Slither RL.")
    parser.add_argument(
        "--model",
        default=str(MODELS_DIR / "model_9_256_256_4.pth"),
        help="Ścieżka do pliku .pth z wagami modelu.",
    )
    args = parser.parse_args()
    play(model_path=args.model)
