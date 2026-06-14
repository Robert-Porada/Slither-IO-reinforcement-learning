"""Wstrzykuje `src/` do sys.path dla testów (układ src/, pakiet nie jest instalowany
editable). Mirror tego, co robią skrypty w `scripts/`."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
