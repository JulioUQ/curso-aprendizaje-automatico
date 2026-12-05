# CLAUDE.md — Curso de Aprendizaje Automático (Parte 2)

Guía breve para trabajar en este repositorio. Si contradice al código, manda
el código: verifica y actualiza este archivo.

## Qué es

- Parte 2 de la ruta de ciencia de datos, continuación del curso de
  Estadística Básica (Parte 1: https://github.com/JulioUQ/Curso-de-Estadistica-Basica,
  referencia técnica y visual en su commit `2ccde83`).
- Repositorio canónico: https://github.com/JulioUQ/curso-aprendizaje-automatico
  (el nombre antiguo, `Aprendizaje-automatico-con-python`, redirige).
- Libro web Quarto en español. Autor y responsable de las decisiones de
  contenido: Julio Úbeda Quesada.

## Arquitectura aprobada

- Seis módulos en `notebooks/NN_slug/` con `teoria.qmd` y `practica.ipynb`:
  `01_fundamentos_aprendizaje`, `02_preparacion_datos`,
  `03_reduccion_dimensionalidad`, `04_agrupamiento`,
  `05_modelos_supervisados`, `06_combinacion_modelos`; proyecto en
  `07_proyecto_integrador/practica.ipynb`.
- Apéndices: `apendices/que_modelo_usar.qmd`, `lectura_critica.qmd` (el antiguo
  Bloque 5), `notacion.qmd`, `glosario.qmd`. Los cuatro están completos y
  publicados.
- Librería del curso en `src/ml_toolkit/` (no instalable). Los cuadernos la
  importan con `sys.path.append("../../src")` desde su carpeta, como
  `stats_toolkit` en la Parte 1; `tests/conftest.py` replica ese mecanismo.
- Convenciones de la Parte 1: objetivos, ideas clave y autoevaluación en cada
  teoría; callout y celda de Colab, ejercicios y soluciones plegables en cada
  práctica; `#| fig-alt` en todas las figuras; identificadores en inglés y
  texto en español; docstrings estilo NumPy.
- Decisión del autor (diferencia deliberada con la Parte 1): las teorías se
  centran en la explicación (intuición, definiciones, interpretación, mapa
  Mermaid) y no tienen bloques `{python}` ni figuras. El código ejecutable y
  los gráficos están en las prácticas, que se ejecutan y validan en el CI.

## Identidad visual y navegación

- `styles.css` (copia de la Parte 1 con los cambios anotados en su cabecera),
  `assets/navegacion.html` (idéntico), `assets/curso.js` (clave de progreso
  `eb-aa-progreso`: no debe leer ni borrar `eb-curso-progreso`, la de la
  Parte 1, que comparte origen en GitHub Pages) y `assets/logo.svg` (propio).
- El orden de páginas lo definen `book.chapters`/`book.appendices` de
  `_quarto.yml`, y lo que se renderiza, la lista `project.render`. Un capítulo
  nuevo se añade en los dos sitios. El menú y la portada solo enlazan a
  páginas existentes o a destinos externos verificados.
- Selectores de `styles.css` que dependen de rutas: `notebooks/0`,
  `01_fundamentos_aprendizaje`, `07_proyecto_integrador`, `apendices/` y
  `laboratorio.html` (sin uso).

## Material original (legado)

- Las carpetas `Bloque *` y `exportar_notebook.py` son el material original del
  máster (enunciados y materiales de la UOC, soluciones propias, datos,
  vídeos). **Se preservan intactas**: no moverlas, editarlas ni borrarlas sin
  aprobación explícita del autor; no reescribir el historial.
- **Nunca entran en el sitio**: `project.render` las excluye y el CI falla si
  `_book/` contiene rutas, nombres o referencias de `Bloque *`.
- Material de terceros: no publicarlo ni copiar su texto; usar enlaces públicos
  comprobables o contenido propio. Verificar la procedencia y licencia de cada
  dato antes de usarlo.
- `.gitattributes` aplica LFS a `*.csv`, `*.png`, `*.html`, `*.mp4`, `*.pkl`…
  en todo el repositorio. No modificarlo sin decisión del autor; tenerlo en
  cuenta antes de añadir datos o imágenes nuevas. Excepciones vigentes, al
  final del archivo, cada una autorizada por el autor; las reglas LFS del
  legado no cambian:
  - `notebooks/02_preparacion_datos/data/*.csv !filter !diff !merge -text`
    (Módulo 2): CSV como archivos Git normales, sin LFS ni conversión de
    finales de línea, para que el derivado se compare byte a byte.
  - `assets/*.html !filter !diff !merge`: el HTML de navegación
    (`assets/navegacion.html`) es texto normal, para que el CI, que no
    descarga objetos LFS, lea el script y no un puntero.
  - `docs/captura-curso.png !filter !diff !merge -text`: la captura del README
    es una imagen normal, para que GitHub la muestre y los clones sin LFS la
    reciban completa.

## Entorno

- Python de referencia: 3.12 (CI). Compatible con 3.13.
- `requirements.txt`: solo mínimos, sin máximos. Los mínimos de las
  bibliotecas de aprendizaje automático aún no están verificados (ver los
  comentarios del archivo). Restricciones conocidas: `umap-learn` 0.6 exige
  `scikit-learn>=1.6`; `imbalanced-learn` 0.14.2 depende de `sklearn-compat`
  0.1.6, que exige `scikit-learn<1.10`; `numba` 0.68 (de `umap-learn`) exige
  `numpy<2.6`. Dependencias opcionales (sentence-transformers, torch): en su
  incremento y fuera del CI.
- Versiones resueltas y probadas el 2026-12-02 (pip check, pytest, render):
  Python 3.12.8 y 3.13.7 con numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
  scikit-learn 1.9.1, imbalanced-learn 0.14.2, umap-learn 0.6.0 (numba
  0.68.1), matplotlib 3.11.2, seaborn 0.13.2, pytest 9.2.0. Quarto local
  1.10.18; el CI instala la última estable.
- Con estas versiones, `umap.UMAP(random_state=...)` emite un `FutureWarning`
  (falta `compatibility_layout`) y un `UserWarning` (`n_jobs` pasa a 1).
  Configuración comprobada en el Módulo 3 (umap-learn 0.6.0): pasar
  `n_jobs=1` siempre y `compatibility_layout=True` (algoritmo de 0.5.x) solo
  si `"compatibility_layout" in inspect.signature(umap.UMAP).parameters`,
  porque el parámetro no existe en 0.5.x (el mínimo declarado es 0.5.7). Así
  el stderr queda vacío sin filtrar avisos. El `ImportWarning` de
  `import umap` (falta TensorFlow) está oculto por los filtros por defecto de
  Python y no aparece en los cuadernos.
- `sklearn.cluster.HDBSCAN` (comprobado con scikit-learn 1.9.1, Módulo 4):
  si no se indica `copy`, emite un `FutureWarning` («The default value of
  `copy` will change from False to True in 1.10»). Pasar `copy=True` de forma
  explícita (el parámetro existe desde la 1.3, anterior al mínimo declarado).
  Con datos densos y distancia euclídea, las etiquetas son idénticas con
  `copy=True`, `copy=False` y sin el parámetro (comprobado con 300 puntos
  aleatorios y `min_cluster_size=10`).

## Comandos locales comprobados (Windows, Git Bash)

```bash
py -3.12 -m venv venv
./venv/Scripts/python.exe -m pip install -r requirements.txt -r requirements-dev.txt
./venv/Scripts/python.exe -m pip check
./venv/Scripts/python.exe -m pytest
quarto render
```

Para revisar el sitio en local: `python -m http.server --directory _book` (sin
servidor no cargan MathJax ni algunos recursos).

## Orden de validación antes de dar algo por bueno

1. `pip check` y `python -m pytest` en el entorno de 3.12.
2. Ejecutar de principio a fin cada práctica tocada con nbclient (directorio
   de trabajo = carpeta del cuaderno) y revisar las salidas, no solo la
   ausencia de errores.
3. `quarto render` sin errores; revisar que `_book/` solo contiene lo previsto
   (el mismo control que el último paso de `ci-check.yml`).
4. Revisión en navegador a 1440, 768 y 375 px: sin desbordamiento, menú usable
   con teclado, enlaces y navegación anterior/siguiente.
5. Revisar `git status` y el diff: los artefactos (`_book/`, `.quarto/`,
   `venv/`, cachés) deben quedar ignorados.

## CI

- `.github/workflows/ci-check.yml` (PR a `main`, job `render-check`): checkout
  sin LFS, Quarto, Python 3.12, instalación, pytest, prácticas
  `notebooks/*/practica*.ipynb` (si no hay, lo registra y sigue), render y
  control de `_book/`. Antes de las prácticas, regenera
  `notebooks/02_preparacion_datos/data/accidentes_preparados.csv` en
  `$RUNNER_TEMP` (`regenerar_preparados.py --comprobar`) y lo compara con el
  versionado: mismas columnas, filas y expedientes, y contenido idéntico byte
  a byte; código 1 ante cualquier diferencia. Comprobado en local; pendiente
  de una ejecución real en GitHub Actions.
- Aún no hay `deploy.yml` ni GitHub Pages.

## Normas de trabajo

- Una tarea cada vez; al terminarla, presentar resultados y esperar revisión.
- Nunca hacer commit, push, etiquetas, PR ni cambios de remoto o de GitHub
  sin autorización explícita del autor.
- Ejecutar yo mismo instalaciones, pruebas y comprobaciones en local, sin
  tocar el Python global.
- Informar con honestidad de lo que no se pudo comprobar.
