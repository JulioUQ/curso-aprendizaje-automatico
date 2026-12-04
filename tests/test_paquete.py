"""
Comprueba el mecanismo de importación de ``ml_toolkit``.

Referencia: la estructura del repositorio. El paquete debe importarse desde
``src/ml_toolkit`` de ESTE repositorio (no desde una copia instalada en el
entorno), y la ruta relativa que usarán los cuadernos de
``notebooks/NN_slug/`` (``../../src``) debe apuntar a ese mismo ``src/``.
"""

from __future__ import annotations

from pathlib import Path

import ml_toolkit

RAIZ = Path(__file__).resolve().parent.parent


def test_ml_toolkit_se_importa_desde_src_de_este_repositorio():
    origen = Path(ml_toolkit.__file__).resolve()
    assert origen == RAIZ / "src" / "ml_toolkit" / "__init__.py"

    # La ruta que añadirán los cuadernos, resuelta desde una carpeta de módulo.
    desde_cuaderno = (RAIZ / "notebooks" / "01_fundamentos_aprendizaje" / ".." / ".." / "src").resolve()
    assert origen.parent.parent == desde_cuaderno
