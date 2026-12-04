"""Comprueba que el sitio generado (_book/) no incluye material de Bloque * ni datos.

Criterio único de exclusión del legado, compartido por ci-check.yml (validación
de cada PR) y deploy.yml (antes de publicar). Se ejecuta desde la raíz del
repositorio, después de `quarto render`. Termina con código 1 si encuentra algo.

El sitio solo debe contener las páginas declaradas en _quarto.yml y los
recursos de Quarto. Se revisan rutas, extensiones, nombres de archivo (también
de recursos copiados) y referencias en el contenido.
"""
import re
import subprocess
import sys
from pathlib import Path

libro = Path("_book")
if not (libro / "index.html").is_file():
    print("Falta _book/index.html")
    sys.exit(1)

salida = subprocess.run(["git", "ls-files", "-z", "--", "Bloque*"],
                        check=True, capture_output=True).stdout.decode("utf-8")
legado = [p for p in salida.split("\0") if p]
nombres_legado = {Path(p).name.lower() for p in legado}
extensiones_prohibidas = {".csv", ".pdf", ".mp4", ".pkl", ".7z", ".pptx", ".zip", ".yml"}
carpetas_legado = re.compile(r"(^|/)(Bloque [^/]*|Data|Imagenes|Visualizaciones|PEC|Teoria|Documentacion de apoyo)(/|$)")
texto_legado = re.compile(r"Bloque [1-5] - |M2[._]891|UbedaQuesadaJulio|UBEDAQUESADAJULIO")

problemas = []
archivos = [p for p in libro.rglob("*") if p.is_file()]
for p in archivos:
    rel = p.relative_to(libro).as_posix()
    if carpetas_legado.search(rel):
        problemas.append(f"ruta del material original: {rel}")
    if p.suffix.lower() in extensiones_prohibidas:
        problemas.append(f"extensión no prevista: {rel}")
    if p.name.lower() in nombres_legado:
        problemas.append(f"nombre de un archivo de Bloque *: {rel}")
    if p.suffix.lower() in {".html", ".json", ".js", ".css", ".xml", ".txt"}:
        if texto_legado.search(p.read_text(encoding="utf-8", errors="ignore")):
            problemas.append(f"referencia al material original en: {rel}")

print(f"Archivos en _book: {len(archivos)}; archivos de Bloque * comparados: {len(legado)}")
if not legado:
    print("No se ha podido leer la lista de archivos de Bloque * (git ls-files vacío).")
    sys.exit(1)
if problemas:
    print("El sitio incluye material de Bloque *:")
    print("\n".join(f"  - {x}" for x in problemas))
    sys.exit(1)
print("El sitio no contiene material de Bloque *.")
