"""
Tests de ``ml_toolkit.preparation`` (Módulo 2).

Referencias independientes: tablas mínimas construidas a mano cuyo resultado
se conoce de antemano (recuentos, máximos y mínimos calculados mentalmente),
propiedades que no deben depender del orden de entrada y el CSV versionado de
``notebooks/02_preparacion_datos/data``. Se prueban sobre todo los casos que
podrían corromper el derivado: claves repetidas, duplicados en conflicto,
uniones que multiplican filas, huérfanos, categorías mal escritas y
desempates de orden.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml_toolkit import preparation as prep

DATOS = Path(__file__).resolve().parent.parent / "notebooks" / "02_preparacion_datos" / "data"


def tablas_minimas():
    """Dos accidentes: A con 3 personas y 2 vehículos, B con 1 persona y 1 vehículo."""
    accidentes = pd.DataFrame({
        "expediente": pd.array(["B", "A"], dtype="string"),
        "fecha": pd.array(["2024-03-02", "2024-03-01"], dtype="string"),
        "hora": pd.array([23, None], dtype="Int64"),
        "distrito": pd.array([" sant marti ", "EIXAMPLE"], dtype="string"),
    })
    personas = pd.DataFrame({
        "expediente": pd.array(["A", "A", "A", "B"], dtype="string"),
        "persona": pd.array([1, 2, 3, 1], dtype="Int64"),
        "rol": pd.array(["conductor", "conductor", "peaton", "conductor"], dtype="string"),
        "edad": pd.array([40, 25, 70, None], dtype="Int64"),
        "lesividad": pd.array(["ileso", "herido leve", "herido grave", "herido leve"], dtype="string"),
    })
    vehiculos = pd.DataFrame({
        "expediente": pd.array(["A", "A", "B"], dtype="string"),
        "vehiculo": pd.array([1, 2, 1], dtype="Int64"),
        "tipo_vehiculo": pd.array(["moto", "camion", "turismo"], dtype="string"),
    })
    meteo = pd.DataFrame({
        "fecha": pd.array(["2024-03-01"], dtype="string"),
        "precipitacion_mm": [2.5],
        "temp_max_c": [15.0],
    })
    return accidentes, personas, vehiculos, meteo


# ---------------------------------------------------------------------------
# Claves y duplicados
# ---------------------------------------------------------------------------

def test_clave_repetida_y_clave_ausente_lanzan_error():
    df = pd.DataFrame({"k": ["a", "a", "b"]})
    with pytest.raises(ValueError, match="no es única"):
        prep.comprobar_clave_unica(df, ["k"], "tabla")
    with pytest.raises(ValueError, match="sin valor"):
        prep.comprobar_clave_unica(pd.DataFrame({"k": ["a", None]}), ["k"], "tabla")


def test_quitar_duplicados_exactos_solo_quita_copias_identicas():
    df = pd.DataFrame({"k": ["a", "a", "a"], "v": [1, 1, 2]})
    limpio, quitadas = prep.quitar_duplicados_exactos(df)
    assert quitadas == 1
    assert limpio.to_dict("list") == {"k": ["a", "a"], "v": [1, 2]}


def test_duplicado_exacto_de_accidente_y_de_dia_se_eliminan():
    acc, per, veh, met = tablas_minimas()
    acc = pd.concat([acc, acc.iloc[[0]]], ignore_index=True)
    met = pd.concat([met, met], ignore_index=True)
    resultado = prep.preparar_accidentes(acc, per, veh, met)
    assert resultado["expediente"].tolist() == ["A", "B"]


def test_misma_clave_con_contenido_distinto_es_un_conflicto():
    acc, per, veh, met = tablas_minimas()
    conflicto = acc.iloc[[0]].assign(hora=pd.array([5], dtype="Int64"))
    with pytest.raises(ValueError, match="accidentes: la clave"):
        prep.preparar_accidentes(pd.concat([acc, conflicto], ignore_index=True), per, veh, met)
    otro_dia = met.assign(temp_max_c=[20.0])
    with pytest.raises(ValueError, match="meteo_diaria: la clave"):
        prep.preparar_accidentes(acc, per, veh, pd.concat([met, otro_dia], ignore_index=True))


def test_persona_repetida_en_un_expediente_lanza_error():
    acc, per, veh, met = tablas_minimas()
    with pytest.raises(ValueError, match="personas: la clave"):
        prep.preparar_accidentes(acc, pd.concat([per, per.iloc[[0]]], ignore_index=True), veh, met)


# ---------------------------------------------------------------------------
# Cardinalidad de las uniones y agregados
# ---------------------------------------------------------------------------

def test_agregar_antes_de_unir_conserva_una_fila_por_accidente():
    acc, per, veh, met = tablas_minimas()
    # Unir directamente personas y vehículos multiplicaría las filas de A: 3 × 2 = 6.
    ingenua = acc.merge(per, on="expediente").merge(veh, on="expediente")
    assert (ingenua["expediente"] == "A").sum() == 6
    resultado = prep.preparar_accidentes(acc, per, veh, met).set_index("expediente")
    assert len(resultado) == 2
    assert resultado.loc["A", "n_personas"] == 3 and resultado.loc["A", "n_vehiculos"] == 2
    assert resultado.loc["B", "n_personas"] == 1 and resultado.loc["B", "n_vehiculos"] == 1


def test_indicadores_objetivo_y_edad_minima_de_conductor():
    acc, per, veh, met = tablas_minimas()
    r = prep.preparar_accidentes(acc, per, veh, met).set_index("expediente")
    assert (r.loc["A", ["hay_moto", "hay_vehiculo_pesado", "hay_peaton", "grave"]] == 1).all()
    assert (r.loc["B", ["hay_moto", "hay_vehiculo_pesado", "hay_peaton", "grave"]] == 0).all()
    # El peatón de 70 años no cuenta como conductor; B solo tiene un conductor sin edad.
    assert r.loc["A", "edad_conductor_min"] == 25
    assert pd.isna(r.loc["B", "edad_conductor_min"])


def test_fallecido_cuenta_como_grave_y_herido_leve_no():
    acc, per, veh, met = tablas_minimas()
    per = per.assign(lesividad=pd.array(["ileso", "ileso", "herido leve", "fallecido"], dtype="string"))
    r = prep.preparar_accidentes(acc, per, veh, met).set_index("expediente")
    assert r.loc["A", "grave"] == 0 and r.loc["B", "grave"] == 1


def test_dia_sin_meteorologia_queda_ausente_sin_perder_filas():
    acc, per, veh, met = tablas_minimas()
    r = prep.preparar_accidentes(acc, per, veh, met).set_index("expediente")
    assert r.loc["A", "precipitacion_mm"] == 2.5
    assert pd.isna(r.loc["B", "precipitacion_mm"]) and pd.isna(r.loc["B", "temp_max_c"])


def test_huerfanos_y_accidentes_sin_vehiculos_lanzan_error():
    acc, per, veh, met = tablas_minimas()
    huerfana = per.iloc[[0]].assign(expediente=pd.array(["Z"], dtype="string"))
    with pytest.raises(ValueError, match="no existen en accidentes"):
        prep.preparar_accidentes(acc, pd.concat([per, huerfana], ignore_index=True), veh, met)
    with pytest.raises(ValueError, match="no tienen filas en vehiculos"):
        prep.preparar_accidentes(acc, per, veh[veh["expediente"] == "A"], met)


def test_valores_fuera_de_vocabulario_o_ausentes_en_el_objetivo():
    acc, per, veh, met = tablas_minimas()
    with pytest.raises(ValueError, match="tipo_vehiculo"):
        prep.preparar_accidentes(acc, per, veh.assign(tipo_vehiculo=pd.array(["moto", "tren", "turismo"],
                                                                           dtype="string")), met)
    with pytest.raises(ValueError, match="lesividad"):
        prep.preparar_accidentes(acc, per.assign(lesividad=pd.array(["ileso", None, "ileso", "ileso"],
                                                                   dtype="string")), veh, met)
    with pytest.raises(ValueError, match="hora"):
        prep.preparar_accidentes(acc.assign(hora=pd.array([24, 1], dtype="Int64")), per, veh, met)


# ---------------------------------------------------------------------------
# Normalización y orden
# ---------------------------------------------------------------------------

def test_normalizar_distrito():
    serie = pd.Series([" sant marti ", "EIXAMPLE", "Sants-Montjuic", None, "Gràcia"], dtype="string")
    resultado = prep.normalizar_distrito(serie)
    assert resultado.tolist()[:3] == ["Sant Martí", "Eixample", "Sants-Montjuïc"]
    assert pd.isna(resultado.iloc[3]) and resultado.iloc[4] == "Gràcia"
    with pytest.raises(ValueError, match="no reconocido"):
        prep.normalizar_distrito(pd.Series(["Badalona"], dtype="string"))


def test_resultado_ordenado_y_mismas_columnas_sea_cual_sea_el_orden_de_entrada(tmp_path):
    acc, per, veh, met = tablas_minimas()
    a = prep.preparar_accidentes(acc, per, veh, met)
    b = prep.preparar_accidentes(acc.iloc[::-1], per.iloc[::-1], veh.iloc[::-1], met)
    assert list(a.columns) == list(prep.COLUMNAS_SALIDA)
    assert a["expediente"].tolist() == ["A", "B"]
    prep.escribir_csv(a, tmp_path / "a.csv")
    prep.escribir_csv(b, tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


# ---------------------------------------------------------------------------
# Datos versionados del Módulo 2
# ---------------------------------------------------------------------------

def test_csv_versionado_coincide_con_el_regenerado(tmp_path):
    destino = tmp_path / "accidentes_preparados.csv"
    prep.escribir_csv(prep.preparar_desde_carpeta(DATOS), destino)
    assert destino.read_bytes() == (DATOS / "accidentes_preparados.csv").read_bytes()


def test_csv_versionado_una_fila_por_expediente_y_objetivo_binario():
    df = pd.read_csv(DATOS / "accidentes_preparados.csv", keep_default_na=False, na_values=[""])
    assert df["expediente"].is_unique and df["expediente"].is_monotonic_increasing
    assert set(df["grave"].unique()) == {0, 1}
    assert list(df.columns) == list(prep.COLUMNAS_SALIDA)
