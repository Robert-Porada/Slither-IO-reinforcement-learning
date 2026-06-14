import pygame
from slither.game.entities.object import Object
from slither.game.config import REWARD_ORB, ORB_ENERGY_PER_RADIUS


class Orb(Object):
    def __init__(self, x: int, y: int, r: int, texture_path: str) -> None:
        super().__init__(x, y, r, r, texture_path)
        self.r = r

    def update(self, player) -> bool:
        if self.object_hitbox.colliderect(player.object_hitbox):
            # Orb dolewa energii proporcjonalnie do rozmiaru (ORB_ENERGY_PER_RADIUS = 4× dawny
            # czas/orba) — wydłuża życie na tyle, by zdążyć dotrzeć do kolejnego orba.
            player.score += self.r * ORB_ENERGY_PER_RADIUS
            player.reward += REWARD_ORB
            return True
        return False
