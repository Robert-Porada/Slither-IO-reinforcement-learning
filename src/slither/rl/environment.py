"""Warstwa pośrednia gra <-> RL.

`SlitherEnv` opakowuje `MainGame` w interfejs w stylu Gym (`reset`/`step`) i jest
jedynym miejscem, które zna jednocześnie świat gry i reprezentację stanu RL.
Logika budowy obserwacji (dawne `Agent.get_state`) żyje tutaj, dzięki czemu
silnik gry nie zależy od części uczącej.
"""

import numpy as np

from slither.game.main_game import MainGame

STATE_SIZE = 9
ACTION_SIZE = 4


class SlitherEnv:
    def __init__(self, headless: bool = False, max_steps_per_episode=None) -> None:
        self.game = MainGame(headless=headless)
        self.max_steps_per_episode = max_steps_per_episode
        self.steps = 0

    def reset(self) -> np.ndarray:
        """Resetuje grę i zwraca stan początkowy."""
        self.game.initialize()
        self.steps = 0
        return self.get_state()

    def step(self, action):
        """Wykonuje akcję i zwraca (stan, nagroda, koniec_gry, wynik)."""
        reward, game_over, score = self.game.play(action)
        self.steps += 1
        return self.get_state(), reward, game_over, score

    @property
    def episode_frames(self) -> int:
        """Długość bieżącego epizodu w klatkach (enkapsuluje dostęp do silnika)."""
        return self.game.player.frame_iteration

    @property
    def truncated(self) -> bool:
        """Czy epizod przekroczył limit kroków (time-limit truncation)."""
        return (
            self.max_steps_per_episode is not None
            and self.steps >= self.max_steps_per_episode
        )

    def get_state(self) -> np.ndarray:
        game = self.game
        state = []
        # Player movement angle normalized
        movement_angle_raw = game.player.movement_angle
        movement_angle_norm = movement_angle_raw / 2 * np.pi
        state.append(movement_angle_norm)

        # X and Y positions of the closest orb [2 values]
        closest_orb_pos = game.player.closest_orb_pos
        if closest_orb_pos:
            closest_orb_1_x = closest_orb_pos[0]
            closest_orb_1_y = closest_orb_pos[1]
            state.append(closest_orb_1_x)
            state.append(closest_orb_1_y)
        else:
            state.append(0)
            state.append(0)

        # X and Y positions of closest enemy segment [2 values]
        closest_enemy_segments_pos = game.player.closest_enemy_segments_pos
        if closest_enemy_segments_pos:
            closest_enemy_segment_1_x = closest_enemy_segments_pos[0]
            closest_enemy_segment_1_y = closest_enemy_segments_pos[1]
            state.append(closest_enemy_segment_1_x)
            state.append(closest_enemy_segment_1_y)
        else:
            state.append(0)
            state.append(0)

        # Player - wall distance for all the walls [4 values]
        player_wall_distance = game.player.distance_from_walls
        if player_wall_distance:
            top_wall_distance = player_wall_distance[0]
            right_wall_distance = player_wall_distance[1]
            left_wall_distance = player_wall_distance[2]
            bottom_wall_distance = player_wall_distance[3]
            state.append(top_wall_distance)
            state.append(right_wall_distance)
            state.append(left_wall_distance)
            state.append(bottom_wall_distance)
        else:
            state.append(0)
            state.append(0)
            state.append(0)
            state.append(0)

        return np.array(state, dtype=float)
