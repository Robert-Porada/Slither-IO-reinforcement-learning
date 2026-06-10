"""Trening agenta DQN. Domyślny punkt wejścia do uczenia nowego modelu.

Po zakończeniu runu (osiągnięto --episodes albo przerwano Ctrl+C) generowany jest
samodokumentujący się raport w `internal_docs/runs/<timestamp>/`
(report.pdf + metrics.csv + config.json).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.rl.agent import Agent, EXPLORATION_FRACTION
from slither.rl.environment import SlitherEnv
from slither.rl.plot_helper import plot
from slither.rl.reporting import (
    MetricsLogger,
    build_run_config,
    generate_report,
    new_run_dir,
)


def train(episodes=None, headless=False, max_steps_per_episode=2000):
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    # Faza eksploracji = EXPLORATION_FRACTION całości (gdy znamy liczbę epizodów).
    exploration_episodes = (
        int(EXPLORATION_FRACTION * episodes) if episodes is not None else None
    )
    agent = Agent(exploration_episodes=exploration_episodes)
    env = SlitherEnv(headless=headless, max_steps_per_episode=max_steps_per_episode)
    state_old = env.reset()

    run_params = {
        "headless": headless,
        "episodes": episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }
    run_config = build_run_config(agent, env, run_params)
    logger = MetricsLogger()
    logger.start()

    cumulative_steps = 0
    episode_losses = []  # straty short-memory w obrębie bieżącego epizodu

    try:
        while True:
            # get move based on state
            final_move = agent.get_action(state_old)

            # perform move and observe new state
            state_new, reward, game_over, score = env.step(final_move)
            cumulative_steps += 1

            # train short memory
            loss = agent.train_short_memory(
                state_old, final_move, reward, state_new, game_over
            )
            if loss is not None:
                episode_losses.append(loss)

            # remember
            agent.remember(state_old, final_move, reward, state_new, game_over)

            state_old = state_new

            # env.truncated = bezpiecznik time-limit; truncated_only = ucięcie bez śmierci w grze.
            truncated_only = env.truncated and not game_over

            if game_over or env.truncated:
                frames = env.episode_frames
                state_old = env.reset()
                agent.number_of_games += 1
                long_loss = agent.train_long_memory()

                if score > record:
                    record = score
                    agent.model.save()
                status = " (truncated)" if truncated_only else ""
                print(
                    "Game", agent.number_of_games, "Score", score,
                    "Record:", record, status,
                )

                plot_scores.append(score)
                total_score += score
                mean_score = total_score / agent.number_of_games
                plot_mean_scores.append(mean_score)

                mean_loss = (
                    sum(episode_losses) / len(episode_losses)
                    if episode_losses
                    else None
                )
                logger.log_episode(
                    episode=agent.number_of_games,
                    score=score,
                    mean_score=mean_score,
                    record=record,
                    frames=frames,
                    epsilon=agent.epsilon,
                    mean_train_loss=mean_loss,
                    long_memory_loss=long_loss,
                    cumulative_steps=cumulative_steps,
                    truncated=truncated_only,
                )
                episode_losses = []

                if not headless:
                    plot(plot_scores, plot_mean_scores)

                if episodes is not None and agent.number_of_games >= episodes:
                    break
    except KeyboardInterrupt:
        print("\nPrzerwano (Ctrl+C) — generuję raport z danych zebranych do tej pory.")
    finally:
        run_dir = new_run_dir()
        pdf_path = generate_report(run_dir, run_config, logger)
        print(f"Raport zapisany: {pdf_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trening agenta DQN dla Slither RL.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=1000,
        help="Liczba epizodów do rozegrania. 0 = bez limitu (kończ Ctrl+C).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Tryb bez okna i bez limitu FPS (szybki trening).",
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=2000,
        help="Bezpiecznik: ucięcie epizodu po N krokach (truncation). Domyślnie 2000.",
    )
    args = parser.parse_args()
    episodes = args.episodes if args.episodes > 0 else None  # 0 -> bez limitu
    train(
        episodes=episodes,
        headless=args.headless,
        max_steps_per_episode=args.max_steps_per_episode,
    )
