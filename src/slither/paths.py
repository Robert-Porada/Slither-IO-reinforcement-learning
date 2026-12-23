"""Centralne ścieżki projektu, niezależne od katalogu uruchomienia.

Wszystkie ścieżki liczone są względem lokalizacji tego pliku, dzięki czemu
zasoby i checkpointy są znajdowane niezależnie od tego, skąd uruchomiono kod.
"""

from pathlib import Path

# .../src/slither/paths.py -> parents[2] == katalog główny repozytorium
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = PROJECT_ROOT / "models"
# Raporty per run treningu (każdy run = podkatalog z timestampem).
# internal_docs/ jest w .gitignore, więc artefakty nie trafiają do repo.
RUNS_DIR = PROJECT_ROOT / "internal_docs" / "runs"


def asset(name: str) -> str:
    """Zwraca bezwzględną ścieżkę do pliku zasobu (jako str dla pygame)."""
    return str(ASSETS_DIR / name)
