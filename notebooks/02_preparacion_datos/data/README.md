# Datos del Módulo 2 — accidentes de tráfico (SINTÉTICOS)

**Todos los datos de esta carpeta son sintéticos.** Los genera
`generar_datos_sinteticos.py` con un generador pseudoaleatorio de semilla fija
(`numpy.random.default_rng(20240101)`). Imitan la *estructura* de los
conjuntos abiertos de accidentes de la Guardia Urbana de Barcelona (tablas de
accidentes, personas y vehículos unidas por número de expediente) y de una
climatología diaria, pero ningún valor procede de esas fuentes. Sirven para
practicar la integración y la limpieza de datos; **no permiten sacar
conclusiones sobre los accidentes de Barcelona** ni sobre ninguna población
real. Los nombres de los diez distritos son los oficiales; las frecuencias y
las relaciones entre variables son inventadas.

## Por qué no se usan los datos abiertos reales

Las fichas oficiales de Open Data BCN (consultadas el 2 de diciembre de 2026)
publican estos conjuntos con licencia
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), que permite
redistribuirlos con atribución:

- [Accidentes gestionados por la Guardia Urbana](https://opendata-ajuntament.barcelona.cat/data/es/dataset/accidents-gu-bcn)
- [Personas involucradas en accidentes](https://opendata-ajuntament.barcelona.cat/data/es/dataset/accidents-persones-gu-bcn)
- [Vehículos implicados en accidentes](https://opendata-ajuntament.barcelona.cat/data/es/dataset/accidents-vehicles-gu-bcn)

Las copias que hay en el material original del repositorio
(`Bloque 1 - …/Data/`) no se pueden identificar con los recursos publicados
hoy: las fichas no dan sumas de comprobación y sus tamaños actuales no
coinciden con los de las copias (los recursos se actualizaron después). La
climatología diaria de AEMET exige una clave personal de su API y no se ha
consultado. Mientras no se descarguen y documenten los recursos oficiales, el
módulo usa datos sintéticos con la misma estructura.

## Archivos

| Archivo | Unidad de observación | Clave | Filas | Origen |
|---|---|---|---|---|
| `accidentes.csv` | un accidente (expediente) | `expediente` (*) | 2424 | generador |
| `personas.csv` | una persona implicada en un accidente | `expediente`, `persona` | 5470 | generador |
| `vehiculos.csv` | un vehículo implicado en un accidente | `expediente`, `vehiculo` | 4207 | generador |
| `meteo_diaria.csv` | un día | `fecha` (*) | 724 | generador |
| `accidentes_preparados.csv` | un accidente (expediente) | `expediente` | 2400 | `regenerar_preparados.py` |

(*) A propósito, la clave no es única en la entrada: `accidentes.csv` tiene 24
filas duplicadas exactamente y `meteo_diaria.csv` un día repetido. Además:
`hora` falta en un 4,8 % de los accidentes y `distrito` en un 2 %; un 8 % de los
distritos está escrito con otras mayúsculas, espacios o sin tildes; `edad`
falta en un 6 % de las personas; y faltan 8 días de meteorología.

### Columnas de entrada

- `accidentes.csv`: `expediente` (texto, `SIN-AAAA-NNNNN`), `fecha`
  (`AAAA-MM-DD`), `hora` (entero 0-23, puede faltar), `distrito` (texto, puede
  faltar o estar mal escrito).
- `personas.csv`: `expediente`, `persona` (número dentro del expediente),
  `rol` (`conductor`, `pasajero`, `peaton`), `edad` (entero, puede faltar),
  `lesividad` (`ileso`, `herido leve`, `herido grave`, `fallecido`).
- `vehiculos.csv`: `expediente`, `vehiculo` (número dentro del expediente),
  `tipo_vehiculo` (`turismo`, `moto`, `furgoneta`, `bicicleta`, `patinete`,
  `autobus`, `camion`).
- `meteo_diaria.csv`: `fecha`, `precipitacion_mm` y `temp_max_c` (un decimal).

## Conjunto preparado: `accidentes_preparados.csv`

Una fila por accidente, ordenada por `expediente`. Lo construye
`ml_toolkit.preparation.preparar_accidentes` solo con transformaciones
deterministas: eliminar duplicados exactos, comprobar claves y vocabularios,
normalizar el distrito, agregar personas y vehículos por expediente (relación
1:N) y unir con la meteorología por fecha (relación N:1). **No** se imputa, no
se escala, no se codifica y no se remuestrea: los valores ausentes quedan como
celdas vacías.

| Columna | Tipo | Definición |
|---|---|---|
| `expediente` | texto | identificador del accidente (clave) |
| `fecha` | texto `AAAA-MM-DD` | fecha del accidente (clave de unión con la meteorología) |
| `mes` | entero 1-12 | mes de `fecha` |
| `dia_semana` | texto | `lunes` … `domingo`, a partir de `fecha` |
| `hora` | entero 0-23 | hora del accidente; vacía si no consta |
| `distrito` | texto | nombre oficial normalizado; vacío si no consta |
| `n_vehiculos` | entero | número de vehículos implicados |
| `hay_moto`, `hay_bicicleta`, `hay_patinete` | 0/1 | algún vehículo de ese tipo |
| `hay_vehiculo_pesado` | 0/1 | algún autobús o camión |
| `n_personas` | entero | personas implicadas (conductores, pasajeros y peatones) |
| `hay_peaton` | 0/1 | algún peatón implicado |
| `edad_conductor_min` | entero | menor edad conocida entre los conductores; vacía si no se conoce ninguna |
| `precipitacion_mm`, `temp_max_c` | real (1 decimal) | meteorología del día; vacías si falta el día |
| `grave` | 0/1 | **variable objetivo**: 1 si alguna persona resultó herida grave o falleció |

`grave` es la única columna calculada a partir de `lesividad`: los recuentos
de heridos no se incluyen porque describen el desenlace que se quiere predecir
(fuga de información).

## Regenerar y comprobar

Hay dos scripts con papeles distintos:

| Script | Qué produce | Desde qué |
|---|---|---|
| `generar_datos_sinteticos.py` | Las **tablas de entrada** sintéticas (`accidentes`, `personas`, `vehiculos`, `meteo_diaria`), con sus defectos a propósito | Una semilla; no lee ningún archivo |
| `regenerar_preparados.py` | El **conjunto preparado** `accidentes_preparados.csv` | Las tablas de entrada de esta carpeta, con `ml_toolkit.preparation` |

### Generador de entradas

Argumentos (todos opcionales; sin ninguno se reproducen byte a byte los cuatro
CSV versionados):

| Argumento | Por defecto | Efecto |
|---|---|---|
| `--semilla` | `20240101` | Semilla de `numpy.random.default_rng`; otra semilla da otro lote |
| `--n-accidentes` | `2400` | Accidentes distintos; además se añaden siempre 24 filas duplicadas exactamente |
| `--prefijo` | `SIN` | Prefijo de los expedientes (`PREFIJO-AAAA-NNNNN`); la numeración se reinicia en cada lote, así que el prefijo distingue lotes |
| `--destino` | esta carpeta | Carpeta donde se escriben los cuatro CSV; se crea si no existe y **se sobrescriben** los CSV que ya haya en ella |

El script informa del número de filas de cada tabla y de los accidentes graves
generados.

### Un lote separado, como el del proyecto integrador

El [proyecto integrador](../../07_proyecto_integrador/practica.ipynb) evalúa el
modelo con un **lote nuevo** del mismo simulador: semilla `20250101`, 1200
accidentes y prefijo `NUE`. No escribe nada en esta carpeta: importa el
generador, llama a `generar_tablas(semilla=20250101, n_accidentes=1200,
prefijo="NUE")`, escribe las tablas con `escribir` en un
`tempfile.TemporaryDirectory()`, las prepara con
`preparation.preparar_desde_carpeta` y borra el directorio al terminar.

Para obtener ese lote en disco, indica siempre un destino distinto de esta
carpeta (si no, se sobrescribirían las entradas versionadas):

```bash
python notebooks/02_preparacion_datos/data/generar_datos_sinteticos.py \
    --semilla 20250101 --n-accidentes 1200 --prefijo NUE --destino /tmp/lote_nue
```

En PowerShell, por ejemplo, `--destino $env:TEMP\lote_nue`. Para preparar
esas tablas, `regenerar_preparados.py` no sirve (lee siempre esta carpeta);
desde Python, con `src/` en la ruta:

```python
from ml_toolkit import preparation
lote = preparation.preparar_desde_carpeta("/tmp/lote_nue")
```

Un lote nuevo del simulador sirve para comprobar que el procedimiento
generaliza a datos que no intervinieron en ninguna decisión, pero sigue siendo
**sintético**: no equivale a validar con datos reales.

### Comandos habituales

Desde la raíz del repositorio:

```bash
# Tablas de entrada (sobrescribe los cuatro CSV de esta carpeta; generados con numpy 2.5.5)
python notebooks/02_preparacion_datos/data/generar_datos_sinteticos.py

# Derivado, en la ruta que se indique
python notebooks/02_preparacion_datos/data/regenerar_preparados.py --salida notebooks/02_preparacion_datos/data/accidentes_preparados.csv

# Comprobación del CI: regenera en un directorio temporal y compara con el versionado
python notebooks/02_preparacion_datos/data/regenerar_preparados.py --comprobar
```

La comprobación exige mismas columnas, mismo número de filas, mismos
expedientes en el mismo orden y contenido idéntico byte a byte (sin
tolerancia numérica: los reales se copian de la entrada, no se calculan).

Estos CSV son archivos Git normales, no LFS: `.gitattributes` tiene una
excepción para `notebooks/02_preparacion_datos/data/*.csv`.
