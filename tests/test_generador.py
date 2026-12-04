"""
Tests de regresión del generador sintético del Módulo 2
(``notebooks/02_preparacion_datos/data/generar_datos_sinteticos.py``).

El generador se parametrizó (semilla, tamaño, prefijo y destino) para que el
proyecto integrador genere un lote de evaluación nuevo sin tocar los CSV
versionados. Estos tests comprueban que:

- con los valores por defecto reproduce byte a byte las entradas versionadas
  (solo con la versión de numpy con la que se generaron: otra versión podría
  producir otros números, y el CI no regenera las entradas);
- otra semilla y otro prefijo dan un lote distinto, del tamaño pedido, que se
  prepara con la misma lógica y cuyos expedientes no coinciden con los
  versionados;
- la línea de órdenes escribe en el destino indicado.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_toolkit import preparation as prep

DATOS = Path(__file__).resolve().parent.parent / "notebooks" / "02_preparacion_datos" / "data"
NUMPY_DE_LOS_VERSIONADOS = "2.5.5"


def cargar_generador():
    spec = importlib.util.spec_from_file_location("generar_datos_sinteticos",
                                                  DATOS / "generar_datos_sinteticos.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


gen = cargar_generador()


@pytest.mark.skipif(np.__version__ != NUMPY_DE_LOS_VERSIONADOS,
                    reason=f"las entradas versionadas se generaron con numpy {NUMPY_DE_LOS_VERSIONADOS}")
def test_valores_por_defecto_reproducen_las_entradas_versionadas(tmp_path):
    tablas, _ = gen.generar_tablas()
    for nombre, df in tablas.items():
        gen.escribir(df, f"{nombre}.csv", tmp_path)
        assert (tmp_path / f"{nombre}.csv").read_bytes() == (DATOS / f"{nombre}.csv").read_bytes(), nombre


def test_misma_semilla_mismo_lote():
    a, ga = gen.generar_tablas(semilla=11, n_accidentes=60, prefijo="T")
    b, gb = gen.generar_tablas(semilla=11, n_accidentes=60, prefijo="T")
    assert ga == gb
    for nombre in a:
        pd.testing.assert_frame_equal(a[nombre], b[nombre])


def test_lote_nuevo_distinto_preparable_y_sin_expedientes_comunes(tmp_path):
    n = 300
    tablas, _ = gen.generar_tablas(semilla=20250101, n_accidentes=n, prefijo="NUE")
    acc = tablas["accidentes"]
    assert len(acc) == n + gen.N_DUPLICADOS
    assert acc["expediente"].str.startswith("NUE-").all()
    for nombre, df in tablas.items():
        gen.escribir(df, f"{nombre}.csv", tmp_path)
    preparado = prep.preparar_desde_carpeta(tmp_path)
    assert len(preparado) == n
    assert list(preparado.columns) == list(prep.COLUMNAS_SALIDA)
    versionados = set(pd.read_csv(DATOS / "accidentes.csv", dtype="string")["expediente"])
    assert versionados.isdisjoint(set(preparado["expediente"]))


def test_linea_de_ordenes_escribe_en_el_destino(tmp_path, capsys):
    destino = tmp_path / "lote"
    gen.main(["--semilla", "5", "--n-accidentes", "40", "--prefijo", "CLI", "--destino", str(destino)])
    assert sorted(p.name for p in destino.iterdir()) == [
        "accidentes.csv", "meteo_diaria.csv", "personas.csv", "vehiculos.csv"]
    assert "accidentes: 64 filas" in capsys.readouterr().out


@pytest.mark.parametrize("kwargs", [{"n_accidentes": 10}, {"prefijo": ""}, {"prefijo": "A-B"}])
def test_argumentos_no_validos(kwargs):
    with pytest.raises(ValueError):
        gen.generar_tablas(**kwargs)
