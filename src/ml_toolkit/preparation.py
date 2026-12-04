"""
preparation.py

Funciones del Módulo 2 — Preparación de datos.

Construyen el conjunto reutilizable ``accidentes_preparados.csv`` a partir de
las cuatro tablas de entrada del módulo (accidentes, personas, vehículos y
meteorología diaria) aplicando **solo transformaciones deterministas**:
validación de claves y valores, eliminación de duplicados exactos,
normalización de categorías, agregación de tablas 1:N y uniones con
cardinalidad comprobada. No se imputa, no se escala, no se codifica con
parámetros aprendidos y no se remuestrea: esas transformaciones dependen de
los datos de entrenamiento y deben hacerse dentro de un ``Pipeline``.

Lo usan el script ``notebooks/02_preparacion_datos/data/regenerar_preparados.py``
(y, con él, la comprobación del CI), los tests y los módulos posteriores.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# Vocabularios
# ----------------------------------------------------------------------------

DISTRITOS = (
    "Ciutat Vella", "Eixample", "Sants-Montjuïc", "Les Corts", "Sarrià-Sant Gervasi",
    "Gràcia", "Horta-Guinardó", "Nou Barris", "Sant Andreu", "Sant Martí",
)
ROLES = ("conductor", "pasajero", "peaton")
LESIVIDADES = ("ileso", "herido leve", "herido grave", "fallecido")
LESIVIDAD_GRAVE = ("herido grave", "fallecido")
TIPOS_VEHICULO = ("turismo", "moto", "furgoneta", "bicicleta", "patinete", "autobus", "camion")
VEHICULOS_PESADOS = ("autobus", "camion")
DIAS_SEMANA = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")

#: Columnas de ``accidentes_preparados.csv``, en este orden.
COLUMNAS_SALIDA = (
    "expediente", "fecha", "mes", "dia_semana", "hora", "distrito",
    "n_vehiculos", "hay_moto", "hay_bicicleta", "hay_patinete", "hay_vehiculo_pesado",
    "n_personas", "hay_peaton", "edad_conductor_min",
    "precipitacion_mm", "temp_max_c",
    "grave",
)

#: Archivos de entrada (en ``notebooks/02_preparacion_datos/data/``).
ARCHIVOS_ENTRADA = {
    "accidentes": "accidentes.csv",
    "personas": "personas.csv",
    "vehiculos": "vehiculos.csv",
    "meteo": "meteo_diaria.csv",
}

_TIPOS_LECTURA = {
    "accidentes": {"expediente": "string", "fecha": "string", "hora": "Int64", "distrito": "string"},
    "personas": {"expediente": "string", "persona": "Int64", "rol": "string",
                 "edad": "Int64", "lesividad": "string"},
    "vehiculos": {"expediente": "string", "vehiculo": "Int64", "tipo_vehiculo": "string"},
    "meteo": {"fecha": "string", "precipitacion_mm": "float64", "temp_max_c": "float64"},
}


# ----------------------------------------------------------------------------
# Lectura y escritura reproducibles
# ----------------------------------------------------------------------------

def leer_entradas(carpeta: str | Path) -> dict[str, pd.DataFrame]:
    """Lee las cuatro tablas de entrada con tipos explícitos.

    Parameters
    ----------
    carpeta : str or Path
        Carpeta que contiene ``accidentes.csv``, ``personas.csv``,
        ``vehiculos.csv`` y ``meteo_diaria.csv``.

    Returns
    -------
    dict of str to DataFrame
        Claves ``"accidentes"``, ``"personas"``, ``"vehiculos"`` y ``"meteo"``.
        Solo la celda vacía se lee como valor ausente (``keep_default_na=False``):
        textos como ``"NA"`` o ``"None"`` no se convierten en ausentes.
    """
    carpeta = Path(carpeta)
    return {
        nombre: pd.read_csv(carpeta / archivo, dtype=_TIPOS_LECTURA[nombre],
                            keep_default_na=False, na_values=[""], encoding="utf-8")
        for nombre, archivo in ARCHIVOS_ENTRADA.items()
    }


def escribir_csv(df: pd.DataFrame, ruta: str | Path) -> None:
    """Escribe un CSV con serialización estable (UTF-8, ``\\n``, un decimal en los reales).

    Parameters
    ----------
    df : DataFrame
        Tabla que se escribe tal cual, en su orden de filas y columnas.
    ruta : str or Path
        Archivo de destino.
    """
    df.to_csv(ruta, index=False, encoding="utf-8", lineterminator="\n",
              na_rep="", float_format="%.1f")


# ----------------------------------------------------------------------------
# Validaciones
# ----------------------------------------------------------------------------

def comprobar_clave_unica(df: pd.DataFrame, clave: list[str], nombre: str) -> None:
    """Lanza ``ValueError`` si alguna combinación de ``clave`` se repite o falta.

    Parameters
    ----------
    df : DataFrame
        Tabla que se comprueba.
    clave : list of str
        Columnas que deben identificar cada fila.
    nombre : str
        Nombre de la tabla, para el mensaje de error.
    """
    if df[clave].isna().any().any():
        raise ValueError(f"{nombre}: hay filas sin valor en la clave {clave}.")
    repetidas = df[df.duplicated(subset=clave, keep=False)]
    if len(repetidas):
        ejemplos = repetidas[clave].drop_duplicates().head(3).to_dict("records")
        raise ValueError(
            f"{nombre}: la clave {clave} no es única ({len(repetidas)} filas comparten clave; "
            f"por ejemplo {ejemplos}). Revisa si son duplicados exactos o registros en conflicto."
        )


def quitar_duplicados_exactos(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Elimina las filas idénticas en todas las columnas y devuelve cuántas se quitaron.

    Como las filas eliminadas son copias exactas, no hay que elegir entre
    versiones distintas: el resultado no depende de cuál se conserve. Las filas
    que solo coinciden en la clave no se tocan (``comprobar_clave_unica`` las
    detecta como conflicto).

    Returns
    -------
    (DataFrame, int)
        Tabla sin duplicados exactos (índice reiniciado) y número de filas quitadas.
    """
    sin_duplicados = df.drop_duplicates(keep="first", ignore_index=True)
    return sin_duplicados, len(df) - len(sin_duplicados)


def _comprobar_valores(serie: pd.Series, permitidos: tuple[str, ...], nombre: str) -> None:
    desconocidos = sorted(set(serie.dropna()) - set(permitidos))
    if desconocidos:
        raise ValueError(f"{nombre}: valores no previstos {desconocidos}.")


def _clave_texto(texto: str) -> str:
    """Forma comparable de un texto: sin tildes, en minúsculas y con espacios simples."""
    sin_tildes = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    return " ".join(sin_tildes.casefold().split())


_DISTRITO_CANONICO = {_clave_texto(d): d for d in DISTRITOS}


def normalizar_distrito(serie: pd.Series) -> pd.Series:
    """Convierte las variantes de escritura de un distrito en su nombre oficial.

    Las variantes que difieren solo en mayúsculas, tildes o espacios se asignan
    al nombre de ``DISTRITOS``. Los ausentes siguen ausentes. Un texto que no
    corresponde a ningún distrito lanza ``ValueError``: no se adivina.
    """
    def convertir(valor):
        if pd.isna(valor):
            return pd.NA
        canonico = _DISTRITO_CANONICO.get(_clave_texto(str(valor)))
        if canonico is None:
            raise ValueError(f"distrito no reconocido: {valor!r}")
        return canonico

    return serie.map(convertir).astype("string")


# ----------------------------------------------------------------------------
# Agregación de las tablas 1:N
# ----------------------------------------------------------------------------

def agregar_personas(personas: pd.DataFrame) -> pd.DataFrame:
    """Resume la tabla de personas (una fila por persona) a una fila por accidente.

    Returns
    -------
    DataFrame
        Índice ``expediente`` (ordenado) y columnas ``n_personas``, ``hay_peaton``,
        ``edad_conductor_min`` (la menor edad conocida entre los conductores;
        ausente si no se conoce ninguna) y ``grave`` (1 si alguna persona resultó
        herida grave o fallecida). ``grave`` es la variable objetivo: ninguna
        otra columna de salida se calcula a partir de la lesividad.
    """
    comprobar_clave_unica(personas, ["expediente", "persona"], "personas")
    _comprobar_valores(personas["rol"], ROLES, "personas.rol")
    _comprobar_valores(personas["lesividad"], LESIVIDADES, "personas.lesividad")
    if personas["lesividad"].isna().any():
        raise ValueError("personas.lesividad: hay valores ausentes y la variable objetivo depende de ella.")

    p = personas.assign(
        es_peaton=(personas["rol"] == "peaton").astype(int),
        es_grave=personas["lesividad"].isin(LESIVIDAD_GRAVE).astype(int),
        edad_conductor=personas["edad"].where(personas["rol"] == "conductor"),
    )
    resumen = p.groupby("expediente", sort=True).agg(
        n_personas=("persona", "size"),
        hay_peaton=("es_peaton", "max"),
        edad_conductor_min=("edad_conductor", "min"),
        grave=("es_grave", "max"),
    )
    return resumen.astype({"n_personas": "int64", "hay_peaton": "int64",
                           "edad_conductor_min": "Int64", "grave": "int64"})


def agregar_vehiculos(vehiculos: pd.DataFrame) -> pd.DataFrame:
    """Resume la tabla de vehículos (una fila por vehículo) a una fila por accidente.

    Returns
    -------
    DataFrame
        Índice ``expediente`` (ordenado) y columnas ``n_vehiculos``, ``hay_moto``,
        ``hay_bicicleta``, ``hay_patinete`` y ``hay_vehiculo_pesado`` (0/1).
    """
    comprobar_clave_unica(vehiculos, ["expediente", "vehiculo"], "vehiculos")
    _comprobar_valores(vehiculos["tipo_vehiculo"], TIPOS_VEHICULO, "vehiculos.tipo_vehiculo")
    tipo = vehiculos["tipo_vehiculo"]
    v = vehiculos.assign(
        moto=(tipo == "moto").astype(int),
        bicicleta=(tipo == "bicicleta").astype(int),
        patinete=(tipo == "patinete").astype(int),
        pesado=tipo.isin(VEHICULOS_PESADOS).astype(int),
    )
    resumen = v.groupby("expediente", sort=True).agg(
        n_vehiculos=("vehiculo", "size"),
        hay_moto=("moto", "max"),
        hay_bicicleta=("bicicleta", "max"),
        hay_patinete=("patinete", "max"),
        hay_vehiculo_pesado=("pesado", "max"),
    )
    return resumen.astype("int64")


# ----------------------------------------------------------------------------
# Construcción del conjunto preparado
# ----------------------------------------------------------------------------

def preparar_accidentes(accidentes: pd.DataFrame, personas: pd.DataFrame,
                        vehiculos: pd.DataFrame, meteo: pd.DataFrame) -> pd.DataFrame:
    """Construye ``accidentes_preparados`` (una fila por accidente) con transformaciones deterministas.

    Pasos: quitar duplicados exactos de accidentes y meteorología; comprobar
    claves únicas; validar fechas, horas y categorías; normalizar el distrito;
    agregar personas y vehículos por expediente; unir con cardinalidad
    comprobada (``one_to_one`` con los agregados y ``many_to_one`` con la
    meteorología); derivar mes y día de la semana; ordenar por expediente.
    Los valores ausentes se conservan como ausentes.

    Raises
    ------
    ValueError
        Si hay claves repetidas que no son duplicados exactos, personas o
        vehículos de expedientes inexistentes, accidentes sin personas o sin
        vehículos, o valores fuera de su vocabulario.
    """
    acc, _ = quitar_duplicados_exactos(accidentes)
    comprobar_clave_unica(acc, ["expediente"], "accidentes")
    met, _ = quitar_duplicados_exactos(meteo)
    comprobar_clave_unica(met, ["fecha"], "meteo_diaria")

    fechas = pd.to_datetime(acc["fecha"], format="%Y-%m-%d", errors="coerce")
    if fechas.isna().any():
        raise ValueError("accidentes.fecha: hay fechas ausentes o con formato distinto de AAAA-MM-DD.")
    horas_validas = acc["hora"].dropna()
    if not horas_validas.between(0, 23).all():
        raise ValueError("accidentes.hora: hay horas fuera del rango 0-23.")

    expedientes = set(acc["expediente"])
    for nombre, tabla in (("personas", personas), ("vehiculos", vehiculos)):
        huerfanos = sorted(set(tabla["expediente"]) - expedientes)
        if huerfanos:
            raise ValueError(f"{nombre}: {len(huerfanos)} expedientes no existen en accidentes "
                             f"(por ejemplo {huerfanos[:3]}).")
        sin_filas = sorted(expedientes - set(tabla["expediente"]))
        if sin_filas:
            raise ValueError(f"accidentes: {len(sin_filas)} expedientes no tienen filas en {nombre} "
                             f"(por ejemplo {sin_filas[:3]}).")

    acc = acc.assign(
        distrito=normalizar_distrito(acc["distrito"]),
        mes=fechas.dt.month.astype("int64"),
        dia_semana=fechas.dt.day_of_week.map(dict(enumerate(DIAS_SEMANA))).astype("string"),
    )

    resultado = (
        acc.merge(agregar_vehiculos(vehiculos), left_on="expediente", right_index=True,
                  how="left", validate="one_to_one")
           .merge(agregar_personas(personas), left_on="expediente", right_index=True,
                  how="left", validate="one_to_one")
           .merge(met, on="fecha", how="left", validate="many_to_one")
    )
    if len(resultado) != len(acc):
        raise ValueError("Las uniones han cambiado el número de accidentes.")

    return (resultado.sort_values("expediente", kind="mergesort")
                     .reset_index(drop=True)
                     .loc[:, list(COLUMNAS_SALIDA)])


def preparar_desde_carpeta(carpeta: str | Path) -> pd.DataFrame:
    """Lee las entradas de ``carpeta`` y devuelve el conjunto preparado."""
    t = leer_entradas(carpeta)
    return preparar_accidentes(t["accidentes"], t["personas"], t["vehiculos"], t["meteo"])
