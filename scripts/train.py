"""Trening agenta DQN. Domyślny punkt wejścia do uczenia nowego modelu."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.rl.agent import Agent
from slither.rl.environment import SlitherEnv
from slither.rl.plot_helper import plot


def train():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    env = SlitherEnv()
    state_old = env.reset()

    while True:
        # get move based on state
        final_move = agent.get_action(state_old)

        # perform move and observe new state
        state_new, reward, game_over, score = env.step(final_move)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, game_over)

        # remember
        agent.remember(state_old, final_move, reward, state_new, game_over)

        state_old = state_new

        if game_over:
            # train the long memory, plot the result
            state_old = env.reset()
            agent.number_of_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()
            print("Game", agent.number_of_games, "Score", score, "Record:", record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.number_of_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)


if __name__ == "__main__":
    train()
