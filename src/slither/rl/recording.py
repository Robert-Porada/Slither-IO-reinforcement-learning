"""Nagrywanie wybranych epizodów treningu do pliku MP4 (diagnostyka jakościowa).

Metryki ilościowe (score, frames, strata) nie pokazują, *jak* agent zachowuje się
w świecie — czy reaguje na ściany, krąży, oscyluje, jak używa boostu. Ten moduł
pozwala zapisać próbkę epizodów jako wideo, żeby można było to obejrzeć.

Klatki zapisywane są **strumieniowo** (`writer.append_data`), więc zużycie pamięci
jest stałe niezależnie od długości epizodu. Enkoder: imageio + imageio-ffmpeg
(binarka ffmpeg w wheelu, bez instalacji systemowej). Nagrywanie jest opcjonalne —
błąd enkodera nie powinien wywalić treningu.
"""

from pathlib import Path

import imageio.v2 as imageio


def should_record(episode_1based: int, every: int) -> bool:
    """Czy nagrać dany epizod (numeracja od 1).

    Nagrywamy epizod 1 (polityka jeszcze losowa — punkt odniesienia), a potem co
    `every` epizodów. `every <= 0` całkowicie wyłącza nagrywanie.
    """
    if every <= 0:
        return False
    return episode_1based == 1 or episode_1based % every == 0


class EpisodeRecorder:
    """Strumieniowy zapis klatek epizodu do pliku MP4 (H.264)."""

    def __init__(self, path: Path, fps: int = 30, downscale: int = 2) -> None:
        self.path = Path(path)
        self.downscale = max(1, int(downscale))
        self.frames = 0
        self._writer = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # macro_block_size=None: nie wymuszaj rozmiaru podzielnego przez 16
            # (po downscale wymiary bywają nietypowe).
            self._writer = imageio.get_writer(
                str(self.path), fps=fps, codec="libx264", macro_block_size=None
            )
        except Exception as exc:  # brak imageio-ffmpeg / problem z enkoderem
            print(f"[recording] Nie udało się otworzyć enkodera dla {self.path}: {exc}")
            self._writer = None

    def add_frame(self, frame) -> None:
        if self._writer is None:
            return
        if self.downscale > 1:
            # Tani downscale przez próbkowanie co N-ty piksel (bez dodatkowych zależności).
            frame = frame[:: self.downscale, :: self.downscale]
        try:
            self._writer.append_data(frame)
            self.frames += 1
        except Exception as exc:
            print(f"[recording] Błąd zapisu klatki do {self.path}: {exc}")
            self.close()

    def close(self) -> None:
        if self._writer is None:
            return
        try:
            self._writer.close()
        except Exception as exc:
            print(f"[recording] Błąd zamknięcia pliku {self.path}: {exc}")
        finally:
            self._writer = None
