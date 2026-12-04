"""
Genera las cuatro tablas de entrada SINTÉTICAS del Módulo 2.

    accidentes.csv     una fila por accidente (con duplicados exactos y variantes
                       de escritura del distrito a propósito)
    personas.csv       una fila por persona implicada
    vehiculos.csv      una fila por vehículo implicado
    meteo_diaria.csv   una fila por día (con días ausentes y un día duplicado)

Los datos imitan la ESTRUCTURA de los conjuntos abiertos de accidentes de la
Guardia Urbana de Barcelona (tablas de accidentes, personas y vehículos unidas
por número de expediente) y de una climatología diaria, pero todos los valores
son inventados con un generador pseudoaleatorio con semilla fija. No contienen
ningún dato real y no permiten sacar conclusiones sobre los accidentes de
Barcelona. Ver README.md de esta carpeta.

Uso (desde cualquier carpeta):

    python notebooks/02_preparacion_datos/data/generar_datos_sinteticos.py

Sin argumentos, sobrescribe los cuatro CSV de esta carpeta con la semilla, el
tamaño y el prefijo de expediente por defecto. Los archivos versionados se
generaron así con numpy 2.5.5; otra versión de numpy podría producir números
distintos, así que el CI no regenera estas entradas: comprueba el derivado
(accidentes_preparados.csv) a partir de ellas.

Para generar otro lote del mismo simulador sin tocar los versionados (lo usa
el proyecto integrador, en un directorio temporal):

    python .../generar_datos_sinteticos.py --semilla 20250101 --n-accidentes 1200 \
        --prefijo NUE --destino OTRA_CARPETA

o, desde Python, ``generar_tablas(semilla, n_accidentes, prefijo)``, que
devuelve las cuatro tablas en memoria.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 20240101
N_ACCIDENTES = 2400
PREFIJO = "SIN"
INICIO = pd.Timestamp("2023-01-01")
N_DIAS = 731  # 2023 y 2024
N_DUPLICADOS = 24  # accidentes duplicados exactamente a propósito
CARPETA = Path(__file__).resolve().parent

DISTRITOS = ["Ciutat Vella", "Eixample", "Sants-Montjuïc", "Les Corts", "Sarrià-Sant Gervasi",
             "Gràcia", "Horta-Guinardó", "Nou Barris", "Sant Andreu", "Sant Martí"]
PESOS_DISTRITO = [0.10, 0.22, 0.11, 0.06, 0.08, 0.07, 0.08, 0.07, 0.07, 0.14]
TIPOS = ["turismo", "moto", "furgoneta", "bicicleta", "patinete", "autobus", "camion"]
PESOS_TIPO = [0.45, 0.22, 0.08, 0.07, 0.06, 0.03, 0.09]
PESOS_HORA = np.array([2, 1.5, 1, 1, 1, 1.5, 3, 5, 7, 6, 5, 5, 6, 7, 7, 6, 6, 7, 7, 6, 5, 4, 3, 2.5])


def escribir(df: pd.DataFrame, nombre: str, carpeta: Path = CARPETA) -> None:
    df.to_csv(Path(carpeta) / nombre, index=False, encoding="utf-8", lineterminator="\n",
              na_rep="", float_format="%.1f")


def variante_de_escritura(nombre: str, rng: np.random.Generator) -> str:
    """Escribe el distrito como lo haría una persona con prisa (mismo distrito, otro texto)."""
    opcion = rng.integers(0, 4)
    if opcion == 0:
        return nombre.upper()
    if opcion == 1:
        return nombre.lower()
    if opcion == 2:
        return f" {nombre}  "
    sin_tildes = (nombre.replace("à", "a").replace("ï", "i").replace("í", "i")
                  .replace("ó", "o").replace("ò", "o"))
    return sin_tildes


def generar_tablas(semilla: int = SEMILLA, n_accidentes: int = N_ACCIDENTES,
                   prefijo: str = PREFIJO) -> tuple[dict[str, pd.DataFrame], int]:
    """Genera las cuatro tablas de entrada en memoria.

    Parameters
    ----------
    semilla : int
        Semilla de ``numpy.random.default_rng``.
    n_accidentes : int
        Número de accidentes distintos (antes de añadir los duplicados exactos).
    prefijo : str
        Prefijo de los expedientes (``PREFIJO-AAAA-NNNNN``). Permite distinguir
        lotes, porque la numeración se reinicia en cada lote.

    Returns
    -------
    tablas : dict
        ``accidentes``, ``personas``, ``vehiculos`` y ``meteo_diaria``.
    n_graves : int
        Accidentes graves generados (antes de duplicar).
    """
    if n_accidentes < N_DUPLICADOS:
        raise ValueError(f"n_accidentes debe ser al menos {N_DUPLICADOS}")
    if not prefijo or "-" in prefijo:
        raise ValueError("prefijo no puede estar vacío ni contener guiones")
    rng = np.random.default_rng(semilla)

    # Meteorología diaria: lluvia más probable en otoño, temperatura estacional.
    dias = pd.date_range(INICIO, periods=N_DIAS, freq="D")
    doy = dias.day_of_year.to_numpy()
    p_lluvia = 0.15 + 0.12 * np.exp(-((doy - 290) / 45.0) ** 2)
    llueve = rng.random(N_DIAS) < p_lluvia
    precip = np.where(llueve, np.round(rng.gamma(0.8, 7.0, N_DIAS) + 0.1, 1), 0.0)
    temp = np.round(19.5 + 8.5 * np.sin(2 * np.pi * (doy - 110) / 365.25) + rng.normal(0, 2.2, N_DIAS), 1)
    meteo = pd.DataFrame({"fecha": dias.strftime("%Y-%m-%d"), "precipitacion_mm": precip, "temp_max_c": temp})

    # Accidentes: fecha, hora y distrito.
    dia_idx = np.sort(rng.integers(0, N_DIAS, n_accidentes))
    hora = rng.choice(24, size=n_accidentes, p=PESOS_HORA / PESOS_HORA.sum())
    distrito = rng.choice(DISTRITOS, size=n_accidentes, p=PESOS_DISTRITO)
    fechas = dias[dia_idx]
    expedientes = []
    contador = {}
    for f in fechas:
        contador[f.year] = contador.get(f.year, 0) + 1
        expedientes.append(f"{prefijo}-{f.year}-{contador[f.year]:05d}")

    filas_veh, filas_per, grave = [], [], []
    for i, exp in enumerate(expedientes):
        n_veh = rng.choice([1, 2, 3], p=[0.35, 0.55, 0.10])
        tipos = list(rng.choice(TIPOS, size=n_veh, p=PESOS_TIPO))
        peatones = 0
        if n_veh == 1 and rng.random() < 0.35:
            peatones = 1 + int(rng.random() < 0.1)

        personas = []  # (rol, edad, vehiculo o None)
        for v, t in enumerate(tipos, start=1):
            filas_veh.append({"expediente": exp, "vehiculo": v, "tipo_vehiculo": t})
            joven = t in ("bicicleta", "patinete")
            edad = int(np.clip(rng.normal(33 if joven else 44, 13), 16 if joven else 18, 88))
            personas.append(("conductor", edad, t))
            if t in ("turismo", "furgoneta", "autobus"):
                for _ in range(rng.poisson(0.4)):
                    personas.append(("pasajero", int(np.clip(rng.normal(38, 18), 1, 92)), t))
        for _ in range(peatones):
            personas.append(("peaton", int(np.clip(rng.normal(50, 21), 4, 95)), None))

        # Gravedad: patrón inventado (moto, peatón, bicicleta o patinete, vehículo pesado,
        # noche y lluvia la hacen más probable).
        noche = hora[i] < 6 or hora[i] >= 22
        lluvia = precip[dia_idx[i]] >= 1.0
        logit = (-4.6 + 1.8 * ("moto" in tipos) + 2.2 * (peatones > 0)
                 + 1.2 * any(t in ("bicicleta", "patinete") for t in tipos)
                 + 1.0 * any(t in ("autobus", "camion") for t in tipos)
                 + 1.1 * noche + 0.8 * lluvia)
        es_grave = rng.random() < 1 / (1 + np.exp(-logit))
        grave.append(es_grave)

        # Lesividad: si el accidente es grave, una persona vulnerable (o cualquiera) resulta
        # herida grave o fallece; el resto, ilesas o con heridas leves.
        lesividad = ["herido leve" if rng.random() < 0.45 else "ileso" for _ in personas]
        if es_grave:
            vulnerables = [k for k, (rol, _, t) in enumerate(personas)
                           if rol == "peaton" or t in ("moto", "bicicleta", "patinete")]
            k = int(rng.choice(vulnerables)) if vulnerables else int(rng.integers(0, len(personas)))
            lesividad[k] = "fallecido" if rng.random() < 0.08 else "herido grave"
        for p, ((rol, edad, _), les) in enumerate(zip(personas, lesividad), start=1):
            filas_per.append({"expediente": exp, "persona": p, "rol": rol, "edad": edad, "lesividad": les})

    accidentes = pd.DataFrame({"expediente": expedientes, "fecha": fechas.strftime("%Y-%m-%d"),
                               "hora": pd.array(hora, dtype="Int64"), "distrito": distrito})
    personas = pd.DataFrame(filas_per).astype({"edad": "Int64"})
    vehiculos = pd.DataFrame(filas_veh)

    # Problemas de calidad introducidos a propósito.
    faltan_hora = rng.random(n_accidentes) < 0.04
    accidentes.loc[faltan_hora, "hora"] = pd.NA
    faltan_distrito = rng.random(n_accidentes) < 0.02
    accidentes["distrito"] = accidentes["distrito"].astype(object)
    accidentes.loc[faltan_distrito, "distrito"] = None
    variantes = (~faltan_distrito) & (rng.random(n_accidentes) < 0.08)
    accidentes.loc[variantes, "distrito"] = [variante_de_escritura(d, rng)
                                             for d in accidentes.loc[variantes, "distrito"]]
    faltan_edad = rng.random(len(personas)) < 0.06
    personas.loc[faltan_edad, "edad"] = pd.NA

    duplicados = accidentes.iloc[np.sort(rng.choice(n_accidentes, size=N_DUPLICADOS, replace=False))]
    accidentes = pd.concat([accidentes, duplicados], ignore_index=True)
    accidentes = accidentes.iloc[rng.permutation(len(accidentes))].reset_index(drop=True)

    dias_sin_dato = np.sort(rng.choice(N_DIAS, size=8, replace=False))
    meteo = meteo.drop(index=dias_sin_dato)
    meteo = pd.concat([meteo, meteo.iloc[[100]]], ignore_index=True)  # un día repetido exactamente

    tablas = {"accidentes": accidentes, "personas": personas, "vehiculos": vehiculos, "meteo_diaria": meteo}
    return tablas, int(np.sum(grave))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genera las tablas de entrada sintéticas del Módulo 2.")
    parser.add_argument("--semilla", type=int, default=SEMILLA)
    parser.add_argument("--n-accidentes", type=int, default=N_ACCIDENTES)
    parser.add_argument("--prefijo", default=PREFIJO)
    parser.add_argument("--destino", type=Path, default=CARPETA,
                        help="carpeta de salida (por defecto, la de este archivo)")
    args = parser.parse_args(argv)

    tablas, n_graves = generar_tablas(args.semilla, args.n_accidentes, args.prefijo)
    args.destino.mkdir(parents=True, exist_ok=True)
    for nombre, df in tablas.items():
        escribir(df, f"{nombre}.csv", args.destino)
    print(f"accidentes: {len(tablas['accidentes'])} filas ({n_graves} graves antes de duplicar); "
          f"personas: {len(tablas['personas'])}; vehículos: {len(tablas['vehiculos'])}; "
          f"días de meteo: {len(tablas['meteo_diaria'])}")


if __name__ == "__main__":
    main()
