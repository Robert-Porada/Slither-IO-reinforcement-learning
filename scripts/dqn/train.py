"""Trening agenta DQN. Domyślny punkt wejścia do uczenia nowego modelu.

Po zakończeniu runu (osiągnięto --episodes albo przerwano Ctrl+C) generowany jest
samodokumentujący się raport w `internal_docs/runs/<timestamp>/`
(report.pdf + metrics.csv + config.json).
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from slither.rl.dqn.agent import Agent, EXPLORATION_FRACTION
from slither.rl.dqn.environment import SlitherEnv, ACTION_SIZE
from slither.rl.dqn.plot_helper import plot
from slither.rl.recording import EpisodeRecorder, should_record
from slither.rl.seeding import resolve_seed, seed_everything
from slither.rl.dqn.reporting import (
    MetricsLogger,
    build_run_config,
    generate_report,
    new_run_dir,
)


def _mean_or_none(xs):
    """Średnia listy albo None dla pustej — wspólny wzorzec metryk per epizod."""
    return sum(xs) / len(xs) if xs else None


def train(
    episodes=None,
    headless=False,
    max_steps_per_episode=2000,
    record_every=0,
    record_fps=30,
    record_downscale=2,
    seed=None,
):
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    # Ziarno ustalamy PRZED budową agenta/env — inicjalizacja sieci (torch) i pierwszy
    # układ mapy (random) mają być odtwarzalne. resolve_seed losuje i tak, gdy nikt nie
    # poda ziarna, więc zalogowany seed czyni każdy run odtwarzalnym po fakcie.
    seed = seed_everything(resolve_seed(seed))
    print(f"[seed] Ziarno tego runu: {seed}")
    # Kadencja uczenia (standardowy DQN vs. dotychczasowy schemat short/long).
    replay_every_step = os.environ.get("SLITHER_REPLAY_EVERY_STEP", "0") == "1"
    if replay_every_step:
        print("[train] Replay co krok (minibatch z replaya zamiast pojedynczej próbki).")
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
        "record_every": record_every,
        "record_fps": record_fps,
        "record_downscale": record_downscale,
        "seed": seed,
        "replay_every_step": replay_every_step,
    }
    run_config = build_run_config(agent, env, run_params)
    logger = MetricsLogger()
    logger.start()

    # Katalog runu tworzymy na starcie (a nie w finally) — nagrania trafiają do
    # run_dir/recordings/ już w trakcie treningu; raport dostanie ten sam run_dir.
    run_dir = new_run_dir()

    def open_recorder(episode_1based):
        """Otwiera recorder dla danego epizodu albo None, gdy nie ma go nagrywać."""
        if not should_record(episode_1based, record_every):
            return None
        path = run_dir / "recordings" / f"ep{episode_1based:05d}.mp4"
        print(f"[recording] Nagrywam epizod {episode_1based} -> {path}")
        return EpisodeRecorder(path, fps=record_fps, downscale=record_downscale)

    cumulative_steps = 0
    episode_losses = []  # straty short-memory w obrębie bieżącego epizodu
    episode_action_counts = [0] * ACTION_SIZE  # rozkład wybranych akcji w epizodzie (diagnostyka kolapsu argmax)
    episode_q_values = []  # śr. max Q(s',·) z kroków short-memory (diagnostyka przeszacowania)
    recorder = open_recorder(1)  # number_of_games==0 -> rozgrywany epizod to nr 1

    try:
        while True:
            # get move based on state
            final_move = agent.get_action(state_old)
            episode_action_counts[final_move.index(1)] += 1  # one-hot -> indeks akcji

            # perform move and observe new state
            state_new, reward, game_over, score = env.step(final_move)
            cumulative_steps += 1

            if recorder is not None:
                recorder.add_frame(env.capture_frame())

            # remember PRZED treningiem, by minibatch replay widział też najświeższą tranzycję.
            agent.remember(state_old, final_move, reward, state_new, game_over)

            # Kadencja uczenia: replay_every_step -> minibatch z replaya CO KROK (standardowy
            # DQN, ~100x więcej zdekorelowanych aktualizacji); inaczej dotychczasowy schemat
            # (pojedyncza próbka co krok + jeden batch na epizod przy końcu epizodu).
            if replay_every_step:
                loss = agent.train_long_memory()
            else:
                loss = agent.train_short_memory(
                    state_old, final_move, reward, state_new, game_over
                )
            if loss is not None:
                episode_losses.append(loss)
            # Wartość bootstrapu max Q(s',·) z tego kroku (None na krokach terminalnych).
            if agent.trainer.last_max_q is not None:
                episode_q_values.append(agent.trainer.last_max_q)

            state_old = state_new

            # env.truncated = bezpiecznik time-limit; truncated_only = ucięcie bez śmierci w grze.
            truncated_only = env.truncated and not game_over

            if game_over or env.truncated:
                frames = env.episode_frames
                orbs_eaten = env.orbs_eaten  # czytamy PRZED resetem (reset tworzy nowego gracza)
                # Przyczynę śmierci czytamy PRZED resetem (reset tworzy nowego gracza).
                death_cause = env.death_cause if game_over else (
                    "truncated" if truncated_only else None
                )

                # Domknij nagranie zakończonego epizodu przed resetem.
                if recorder is not None:
                    recorder.close()
                    recorder = None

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

                mean_loss = _mean_or_none(episode_losses)
                mean_max_q = _mean_or_none(episode_q_values)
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
                    death_cause=death_cause,
                    orbs_eaten=orbs_eaten,
                    action_counts=list(episode_action_counts),
                    mean_max_q=mean_max_q,
                )
                episode_losses = []
                episode_action_counts = [0] * ACTION_SIZE
                episode_q_values = []

                if not headless:
                    plot(plot_scores, plot_mean_scores)

                if episodes is not None and agent.number_of_games >= episodes:
                    break

                # Po inkrementacji number_of_games to numer właśnie ukończonego epizodu;
                # kolejny rozgrywany epizod ma numer number_of_games + 1.
                recorder = open_recorder(agent.number_of_games + 1)
    except KeyboardInterrupt:
        print("\nPrzerwano (Ctrl+C) — generuję raport z danych zebranych do tej pory.")
    finally:
        if recorder is not None:
            recorder.close()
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
    parser.add_argument(
        "--record-every",
        type=int,
        default=0,
        help="Nagraj co N-ty epizod do MP4 (plus epizod 1). 0 = wyłączone (domyślnie).",
    )
    parser.add_argument(
        "--record-fps",
        type=int,
        default=30,
        help="Liczba klatek/s nagrania (tempo odtwarzania). Domyślnie 30.",
    )
    parser.add_argument(
        "--record-downscale",
        type=int,
        default=2,
        help="Całkowity współczynnik pomniejszenia nagrania (2 = 1024x768 -> 512x384). Domyślnie 2.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Ziarno losowości (random/numpy/torch + układ mapy). Pomiń = z env SLITHER_SEED "
        "lub wylosowane i zalogowane. Ustal jawnie do porównań A/B (protokół, sekcja C).",
    )
    args = parser.parse_args()
    episodes = args.episodes if args.episodes > 0 else None  # 0 -> bez limitu
    train(
        episodes=episodes,
        headless=args.headless,
        max_steps_per_episode=args.max_steps_per_episode,
        record_every=args.record_every,
        record_fps=args.record_fps,
        record_downscale=args.record_downscale,
        seed=args.seed,
    )
