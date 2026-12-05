<div align="center">

![Curso](https://img.shields.io/badge/CURSO-6A1B9A?style=for-the-badge) ![Ruta de ciencia de datos 2/3](https://img.shields.io/badge/RUTA_DE_CIENCIA_DE_DATOS-2%2F3-8E24AA?style=for-the-badge)

# Aprendizaje automático con Python

Curso de aprendizaje automático con Python, escrito como libro web: seis módulos de teoría y práctica, un proyecto integrador, cuatro apéndices y una librería propia con tests.

[![Curso en vivo: Abrir el libro](https://img.shields.io/badge/CURSO_EN_VIVO-Abrir_el_libro-2EA043?style=for-the-badge&logo=googlechrome&logoColor=white)](https://juliouq.github.io/curso-aprendizaje-automatico/)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Quarto](https://img.shields.io/badge/Quarto-39729E?style=flat-square&logo=quarto&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

<sub>Ruta de ciencia de datos: [1. Estadística básica](https://github.com/JulioUQ/Curso-de-Estadistica-Basica) → **2. Aprendizaje automático** → [3. Deep learning](https://github.com/JulioUQ/curso-deep-learning)</sub>

<img src="docs/captura-curso.png" alt="Portada del curso publicado: menú de módulos y presentación del curso con sus accesos" width="100%" />

</div>

---

## Descripción general

Curso práctico para aprender aprendizaje automático, de la preparación de los datos a la evaluación de modelos combinados. Cada módulo combina un capítulo de teoría (intuición, definiciones, ejemplos y una autoevaluación) con un cuaderno de práctica con ejercicios y soluciones. El hilo conductor es un caso de accidentes de tráfico **sintéticos**, generado con semilla fija: sobre él se comparan procedimientos con reglas fijadas de antemano y se evalúa siempre con datos que no intervinieron en ninguna decisión.

Es el segundo paso de la ruta de ciencia de datos, después de [estadística básica](https://github.com/JulioUQ/Curso-de-Estadistica-Basica), y continúa con [deep learning](https://github.com/JulioUQ/curso-deep-learning).

## Contenido

| Módulo | Temas | Caso práctico |
| --- | --- | --- |
| [1. Fundamentos del aprendizaje automático](notebooks/01_fundamentos_aprendizaje/teoria.qmd) | Tipos de tareas, entrenamiento y prueba, validación cruzada, sobreajuste, matriz de confusión, curva ROC | [Iris como tarea binaria](notebooks/01_fundamentos_aprendizaje/practica.ipynb): *versicolor* frente a las otras especies, con KNN |
| [2. Preparación de datos](notebooks/02_preparacion_datos/teoria.qmd) | Unidad de observación, claves y uniones, duplicados, ausentes, codificación, escalado, *pipelines*, fuga de información, clases desequilibradas | [Cuatro tablas sintéticas de accidentes](notebooks/02_preparacion_datos/practica.ipynb) (accidentes, personas, vehículos y meteorología) unidas en una fila por accidente |
| [3. Reducción de dimensionalidad](notebooks/03_reduccion_dimensionalidad/teoria.qmd) | PCA, varianza explicada y cargas, t-SNE, UMAP | [Accidentes preparados en el Módulo 2](notebooks/03_reduccion_dimensionalidad/practica.ipynb): seis variables numéricas proyectadas y mapeadas |
| [4. Agrupamiento](notebooks/04_agrupamiento/teoria.qmd) | k-means, jerárquico, DBSCAN, HDBSCAN, silueta, TF-IDF | [Tres escenarios sintéticos](notebooks/04_agrupamiento/practica.ipynb) (nubes, lunas con ruido y datos sin estructura) y un corpus original de 36 descripciones de recetas redactadas para el curso |
| [5. Modelos supervisados](notebooks/05_modelos_supervisados/teoria.qmd) | KNN, SVM, árboles de decisión, escalado, hiperparámetros, precisión media (AP), evaluación de una regresión | [Gravedad de los accidentes sintéticos](notebooks/05_modelos_supervisados/practica.ipynb) y una relación no lineal simulada para la regresión |
| [6. Combinación de modelos](notebooks/06_combinacion_modelos/teoria.qmd) | *Bagging*, Random Forest, *boosting*, *stacking* y cascada | [Los mismos accidentes y particiones](notebooks/06_combinacion_modelos/practica.ipynb), con el criterio de selección y el umbral fijados antes de abrir la prueba |

Además:

- Un [**proyecto integrador**](notebooks/07_proyecto_integrador/practica.ipynb) que aplica los seis módulos al caso de accidentes: elige el procedimiento con un lote de desarrollo de 2400 accidentes y lo evalúa una sola vez con un lote nuevo de 1200, generado con otra semilla del mismo simulador.
- Cuatro **apéndices**: [¿Qué modelo usar?](apendices/que_modelo_usar.qmd), [lectura crítica de artículos](apendices/lectura_critica.qmd) (aplicada al artículo de XGBoost), [notación](apendices/notacion.qmd) y [glosario](apendices/glosario.qmd).

Los datos de accidentes imitan la estructura de los datos abiertos de la Guardia Urbana de Barcelona, pero ningún valor procede de ellos: no permiten sacar conclusiones sobre accidentes reales. Su origen y cómo se regeneran se explican en [`notebooks/02_preparacion_datos/data/README.md`](notebooks/02_preparacion_datos/data/README.md).

## Tecnologías y herramientas

| Ámbito | Herramientas |
| --- | --- |
| Publicación | Quarto (libro web), Mermaid, GitHub Pages |
| Modelado | scikit-learn, imbalanced-learn, UMAP |
| Datos y cálculo | Python, NumPy, pandas, SciPy |
| Visualización | matplotlib, seaborn |
| Calidad | pytest, ejecución de las prácticas y comprobación del sitio con GitHub Actions |

## Estructura del proyecto

```text
.
├── _quarto.yml                  # Configuración del libro: capítulos y páginas que se publican
├── index.qmd                    # Portada
├── references.bib               # Bibliografía de los apéndices
├── styles.css, assets/          # Estilos, logotipo y script de cuestionarios
├── docs/                        # Captura de la portada para este README
├── notebooks/
│   ├── 01_fundamentos_aprendizaje/ … 06_combinacion_modelos/   # teoria.qmd + practica.ipynb
│   ├── 02_preparacion_datos/data/   # CSV sintéticos, generador y README de los datos
│   └── 07_proyecto_integrador/
├── apendices/                   # Qué modelo usar, lectura crítica, notación y glosario
├── src/ml_toolkit/              # Librería del curso (preparación de los datos)
├── tests/                       # Tests de ml_toolkit y del generador
├── .github/workflows/           # ci-check.yml (valida cada pull request) y deploy.yml (publica)
└── Bloque 1 - … / … / Bloque 5 - …   # Material anterior, excluido del libro Quarto
```

Las carpetas `Bloque *` conservan el material con el que empezó el repositorio. El libro no las usa: `_quarto.yml` declara una a una las páginas que se publican, y el flujo de comprobación verifica que el sitio no incluye nada de ellas.

## Instalación y uso

Requisitos: [Quarto CLI](https://quarto.org/docs/get-started/) y [Python](https://www.python.org/downloads/) 3.12, la versión que usa la integración continua.

El curso está en la rama `main`. Las carpetas `Bloque *` guardan sus archivos grandes en Git LFS y el curso no los necesita, así que se puede clonar sin descargarlos. En Windows PowerShell:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/JulioUQ/curso-aprendizaje-automatico.git
cd curso-aprendizaje-automatico
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
quarto preview
```

`GIT_LFS_SKIP_SMUDGE` hace que Git LFS deje en esas carpetas solo los punteros, en lugar de los archivos; sin Git LFS instalado, el clon queda igual. `py -3.12` usa el lanzador de Python para Windows y crea el entorno con esa versión aunque haya otras instaladas. Una vez activado el entorno, `python` es el del entorno. `quarto preview` renderiza el libro y lo abre en el navegador con recarga automática; `quarto render` genera el sitio en `_book/`. Para ejecutar los tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

Para comprobar que el conjunto preparado del Módulo 2 coincide con el que se regenera desde sus tablas de entrada:

```powershell
python notebooks/02_preparacion_datos/data/regenerar_preparados.py --comprobar
```

**Google Colab.** Cada práctica empieza con un apartado «Ejecutar este cuaderno» con dos enlaces directos a su versión en `main`: abrirla en Colab y verla o descargarla en GitHub. Colab abre solo el cuaderno; en las prácticas que leen datos (módulos 2, 3, 5 y 6) y en el proyecto integrador, la celda siguiente descarga una copia parcial del repositorio (solo `notebooks/` y `src/`, sin las carpetas `Bloque *`) y se sitúa en la carpeta del cuaderno. El apartado explica también cómo subir los archivos a mano sin descargar el repositorio.

Los cambios se trabajan en la rama `test` y llegan a `main` mediante pull request. El flujo `ci-check.yml` valida cada pull request antes de fusionar, y `deploy.yml` publica el libro en [GitHub Pages](https://juliouq.github.io/curso-aprendizaje-automatico/) cada vez que se integra uno en `main`.

## Aspectos técnicos destacados

- **Prácticas ejecutables.** Los siete cuadernos guardan sus salidas y se ejecutan de principio a fin desde su carpeta, sin errores, con el mismo procedimiento que el flujo de integración continua.
- **Datos derivados comprobables.** `regenerar_preparados.py --comprobar` reconstruye el conjunto preparado del Módulo 2 en un directorio temporal y exige que coincida byte a byte con el versionado. El generador de las tablas de entrada reproduce los CSV versionados con sus valores por defecto y tiene tests de regresión.
- **Evaluación separada en el proyecto.** El lote de evaluación se genera durante la ejecución, con otra semilla y otro prefijo de expediente, en una carpeta temporal que se borra al terminar. No interviene en ninguna decisión hasta la última tarea.
- **Flujo de comprobación.** `ci-check.yml` instala las dependencias con Python 3.12, ejecuta pytest, comprueba el CSV derivado, ejecuta todas las prácticas, renderiza el libro y verifica que el sitio no contiene datos ni material de las carpetas `Bloque *`.
- **Se publica lo que se ha comprobado.** `deploy.yml` vuelve a renderizar el libro, le aplica el mismo control y publica exactamente ese sitio en la rama `gh-pages`, sin renderizar de nuevo.

Estas comprobaciones se ejecutan en local (Windows, Python 3.12.8 y Quarto 1.10.18) y en GitHub Actions (Ubuntu, Python 3.12 y la última versión de Quarto).

## Autor

**Julio Úbeda Quesada** · Data Scientist

[![Portfolio](https://img.shields.io/badge/Portfolio-0B2545?style=flat-square&logo=astro&logoColor=white)](https://juliouq.github.io/Portfolio-Web---JulioUQ/es/) [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square)](https://www.linkedin.com/in/juliouq/) [![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/JulioUQ)

<sub>Material elaborado durante el Máster Universitario en Ciencia de Datos.</sub>
