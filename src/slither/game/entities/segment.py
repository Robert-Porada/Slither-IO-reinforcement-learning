import pygame

from slither.game.entities.object import Object


class Segment(Object):
    def __init__(self, x, y, w, h, texture_path):
        super().__init__(x, y, w, h, texture_path)
        self.w = w
        self.h = h


def follow_chain(segments, head_hitbox, segment_dis, speed):
    """Przesuwa kolejne segmenty w stronę poprzednika (pierwszy goni głowę), po kolei.

    Gorąca pętla (setki segmentów na klatkę), więc bez wywołań metod i list pomocniczych.
    Arytmetyka i przypisania do Rect (zaokrąglanie do int) są takie same jak w dawnym
    `Segment.update`, więc ruch jest bit-identyczny.
    """
    target_x, target_y = head_hitbox.x, head_hitbox.y
    for segment in segments:
        hitbox = segment.object_hitbox
        x, y = hitbox.x, hitbox.y
        dx = target_x - x
        dy = target_y - y
        vector_len = (dx * dx + dy * dy) ** (1 / 2)  # dx, dy całkowite: dx*dx == dx**2
        if vector_len >= segment_dis:
            hitbox.x = x + dx / vector_len * speed
            hitbox.y = y + dy / vector_len * speed
            x, y = hitbox.x, hitbox.y  # po zaokrągleniu przez Rect
        target_x, target_y = x, y
