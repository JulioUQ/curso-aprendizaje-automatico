"""
Regenera accidentes_preparados.csv a partir de las cuatro tablas de entrada
versionadas de esta carpeta, o comprueba que el archivo versionado coincide con
el regenerado.

Usa ml_toolkit.preparation (src/ml_toolkit), el mismo código que los tests y
los módulos posteriores. Solo aplica transformaciones deterministas.

Uso, desde la raíz del repositorio:

    # Escribir el derivado en otra ruta (nunca toca el versionado salvo que se indique)
    python notebooks/02_preparacion_datos/data/regenerar_preparados.py --salida RUTA.csv

    # Regenerar en un directorio temporal y comparar con el versionado (lo usa el CI)
    python notebooks/02_preparacion_datos/data/regenerar_preparados.py --comprobar [--temporal DIR]

    # Comparar con otro archivo en lugar del versionado (para pruebas)
    python notebooks/02_preparacion_datos/data/regenerar_preparados.py --comprobar --versionado OTRO.csv

La comparación exige las mismas columnas en el mismo orden, el mismo número de
filas, los mismos expedientes en el mismo orden y, además, el mismo contenido
byte a byte: no hay tolerancia numérica porque los únicos reales
(precipitacion_mm y temp_max_c) se copian de la entrada con un decimal y no se
calculan. Devuelve código 1 ante cualquier diferencia.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

CARPETA = Path(__file__).resolve().parent
RAIZ = CARPETA.parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from ml_toolkit import preparation  # noqa: E402

VERSIONADO = CARPETA / "accidentes_preparados.csv"


def regenerar(destino: Path) -> pd.DataFrame:
    df = preparation.preparar_desde_carpeta(CARPETA)
    preparation.escribir_csv(df, destino)
    return df


def comparar(generado: Path, versionado: Path) -> list[str]:
    problemas = []
    if not versionado.exists():
        return [f"no existe {versionado}"]
    leer = lambda p: pd.read_csv(p, dtype="string", keep_default_na=False)  # noqa: E731
    a, b = leer(generado), leer(versionado)
    if list(a.columns) != list(b.columns):
        problemas.append(f"columnas distintas: regenerado {list(a.columns)} / versionado {list(b.columns)}")
    if len(a) != len(b):
        problemas.append(f"número de filas distinto: regenerado {len(a)} / versionado {len(b)}")
    elif "expediente" in a and "expediente" in b and not a["expediente"].equals(b["expediente"]):
        problemas.append("los expedientes (o su orden) no coinciden")
    if not problemas and not a.equals(b):
        distintas = (a != b).any(axis=1)
        problemas.append(f"{int(distintas.sum())} filas con valores distintos "
                         f"(primera: expediente {a.loc[distintas.idxmax(), 'expediente']})")
    if not problemas and generado.read_bytes() != versionado.read_bytes():
        problemas.append("mismo contenido pero distinta serialización (codificación, saltos de línea o formato)")
    return problemas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--salida", type=Path, help="ruta donde escribir el CSV regenerado")
    grupo.add_argument("--comprobar", action="store_true",
                       help="regenerar en un directorio temporal y comparar con el versionado")
    parser.add_argument("--temporal", type=Path, help="directorio para el CSV regenerado (con --comprobar)")
    parser.add_argument("--versionado", type=Path, default=VERSIONADO,
                        help="archivo con el que comparar (por defecto, el versionado)")
    args = parser.parse_args()

    if args.salida:
        df = regenerar(args.salida)
        print(f"Escrito {args.salida} ({len(df)} filas, {df.shape[1]} columnas).")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        carpeta = args.temporal or Path(tmp)
        carpeta.mkdir(parents=True, exist_ok=True)
        generado = carpeta / "accidentes_preparados.csv"
        df = regenerar(generado)
        problemas = comparar(generado, args.versionado)
    if problemas:
        print(f"El derivado regenerado NO coincide con {args.versionado}:")
        print("\n".join(f"  - {p}" for p in problemas))
        return 1
    print(f"El derivado regenerado coincide con {args.versionado} "
          f"({len(df)} filas, {df.shape[1]} columnas, idéntico byte a byte).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
