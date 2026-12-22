import pygame


# Cache przeskalowanych tekstur: (ścieżka, w, h) -> Surface. Wczytywanie PNG z dysku przy
# każdym nowym orbie/segmencie zajmowało ~40% czasu klatki. Tekstury są tylko rysowane
# (blit), nigdy modyfikowane, więc współdzielenie jednej Surface jest bezpieczne.
_TEXTURE_CACHE = {}


def _load_texture(texture_path, w, h):
    key = (texture_path, w, h)
    texture = _TEXTURE_CACHE.get(key)
    if texture is None:
        texture = pygame.transform.scale(pygame.image.load(texture_path), (w, h))
        _TEXTURE_CACHE[key] = texture
    return texture


class Object:
    def __init__(self, x, y, w, h, texture_path) -> None:
        self.object_hitbox = pygame.Rect(x, y, w, h)
        self.texture = _load_texture(texture_path, w, h)
    
    def render(self, window: object, camera: object) -> None:
        window.blit(self.texture, camera.translate(self.object_hitbox.x, self.object_hitbox.y))