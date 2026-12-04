"""
Configuración común de la suite de tests de ``ml_toolkit``.

``ml_toolkit`` no es un paquete instalable: los capítulos y notebooks lo
importan añadiendo ``src/`` a ``sys.path`` (``sys.path.append("../../src")``
desde ``notebooks/NN_slug/``), igual que ``stats_toolkit`` en la Parte 1.
Aquí se replica ese mismo mecanismo para los tests, sin instalar nada.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
