import re
import sys
from typing import List

"""
phrase_splitter.py  –  Versión Python que replica la lógica híbrida solicitada
--------------------------------------------------------------------------
• "Da peso" a los saltos de línea: si una línea parece encabezado de artículo,
  capítulo o título y no acaba en signo de puntuación, se le añade un punto.
• Añade espacio tras un punto si está seguido inmediatamente de una letra
  (para evitar "espai.I").
• Evita cortar en abreviaciones comunes.
• Divide el texto en frases usando una expresión regular clásica:
      [.!?]\s+[A-ZÀ-Ü]
  (los espacios incluyen saltos de línea, de modo que el punto añadido al final
   de una línea se convierte en un buen sitio de corte si la línea siguiente
   empieza en mayúscula).

Uso:
    python phrase_splitter.py archivo_entrada.md [salida.txt]
    # si no se pasa archivo, lee de stdin.
"""

ABREVIACIONES = {
    "Sr.", "Sra.", "Dr.", "Dra.", "etc.", "p. ej.", "vs.", "U.S.A.", "E.E.U.U.",
    "núm.", "Prof.", "Av.", "c.", "Pg.", "Pº", "Mn.", "Art.", "Cap.", "Sec.",
    "Vol.", "Ed.", "Inc.", "Ltd.", "Co.", "Corp.", "S.A.", "S.L.", "C.B.",
    "Excm.", "Ilm.", "Rvd.", "Mons.", "P.", "Hno.", "Sta.", "Sto.", "Dpto.",
    "Gral.", "Admón.", "Coord.", "Dir.", "Subdir.", "Jefe", "Subjefe"
}

# Patrones más completos para detectar encabezados estructurales
HEADER_PATTERNS = (
    "Art. ", "CAPÍTOL ", "CAPITOL ", "Artículo ", "Article ",
    "Cap. ", "Capítulo ", "Chapter ", "Sec. ", "Sección ", "Section ",
    "Título ", "Title ", "Anexo ", "Annex ", "Apéndice ", "Appendix ",
    "Disposición ", "Cláusula ", "Norma ", "Regla ", "Punto "
)

# Regex para líneas en mayúsculas (títulos)
UPPER_RE = re.compile(r"^[A-ZÀ-Ü][A-ZÀ-Ü\s\-\.\d]{3,120}$")

# Regex para detectar patrones estructurales más específicos
STRUCTURAL_PATTERNS = [
    re.compile(r"^Art\.\s*\d+", re.IGNORECASE),           # Art. 1, Art. 23
    re.compile(r"^Artículo\s+\d+", re.IGNORECASE),       # Artículo 1
    re.compile(r"^Article\s+\d+", re.IGNORECASE),        # Article 1
    re.compile(r"^Cap\.\s*\d+", re.IGNORECASE),          # Cap. 1
    re.compile(r"^Capítulo\s+\d+", re.IGNORECASE),       # Capítulo 1
    re.compile(r"^Chapter\s+\d+", re.IGNORECASE),        # Chapter 1
    re.compile(r"^Sec\.\s*\d+", re.IGNORECASE),          # Sec. 1
    re.compile(r"^Sección\s+\d+", re.IGNORECASE),        # Sección 1
    re.compile(r"^Section\s+\d+", re.IGNORECASE),        # Section 1
    re.compile(r"^Título\s+\d+", re.IGNORECASE),         # Título 1
    re.compile(r"^Title\s+\d+", re.IGNORECASE),          # Title 1
    re.compile(r"^Anexo\s+[A-Z0-9]+", re.IGNORECASE),    # Anexo 1, Anexo A
    re.compile(r"^Annex\s+[A-Z0-9]+", re.IGNORECASE),    # Annex 1, Annex A
    re.compile(r"^Apéndice\s+[A-Z0-9]+", re.IGNORECASE), # Apéndice A
    re.compile(r"^Appendix\s+[A-Z0-9]+", re.IGNORECASE), # Appendix A
    re.compile(r"^Disposición\s+\w+", re.IGNORECASE),    # Disposición adicional
    re.compile(r"^Cláusula\s+\d+", re.IGNORECASE),       # Cláusula 1
]

# Regex para detectar un punto SIN espacio después
NO_SPACE_AFTER_DOT_RE = re.compile(r"\.(?=\S)")

# Regex principal para cortes (tras preprocesado)
SENTENCE_SPLIT_RE = re.compile(r"[.!?]\s+[A-ZÀ-Ü]", re.MULTILINE)


def preprocess_text(text: str) -> str:
    """Añade espacios y puntos donde falten antes del split."""
    # 1. Añadir espacio después de punto si falta
    text = NO_SPACE_AFTER_DOT_RE.sub(". ", text)

    # 2. Detectar y separar múltiples artículos en la misma línea
    text = separar_articulos_multiples(text)

    # 3. Procesar línea por línea para añadir punto final a encabezados
    new_lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:  # línea vacía
            new_lines.append(line)
            continue

        # Quitar markdown (#, *, etc.) al inicio para analizar
        clean_start = stripped.lstrip("#* ")

        necesita_punto = False
        ultimo = clean_start[-1] if clean_start else ""
        
        if ultimo not in ".!?:":  # Incluir ':' como válido para títulos
            # Verificar patrones estructurales específicos
            for pattern in STRUCTURAL_PATTERNS:
                if pattern.match(clean_start):
                    necesita_punto = True
                    break
            
            # Si no coincide con patrones específicos, verificar patrones generales
            if not necesita_punto:
                if (clean_start.startswith(HEADER_PATTERNS) or 
                    UPPER_RE.match(clean_start) or
                    es_titulo_o_instruccion(clean_start)):
                    necesita_punto = True
        
        if necesita_punto:
            # Mantener el mismo espacio derecha pero con punto al final
            line = line.rstrip() + "."
        new_lines.append(line)

    return "\n".join(new_lines)


def separar_articulos_multiples(text: str) -> str:
    """Detecta líneas con múltiples artículos y los separa."""
    new_lines: List[str] = []
    
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            new_lines.append(line)
            continue
        
        # Buscar múltiples artículos en la misma línea
        # Patrón: "Art. X. [contenido] Art. Y. [contenido]"
        articulos = re.split(r'(\bArt\.\s+\d+(?:\s+bis)?\.)', stripped)
        
        if len(articulos) > 3:  # Si hay múltiples artículos
            linea_actual = ""
            for i, parte in enumerate(articulos):
                if not parte.strip():
                    continue
                    
                if re.match(r'\bArt\.\s+\d+(?:\s+bis)?\.', parte):
                    # Es un inicio de artículo
                    if linea_actual.strip():
                        new_lines.append(linea_actual.strip())
                    linea_actual = parte
                else:
                    # Es contenido del artículo
                    linea_actual += " " + parte.strip()
            
            # Añadir la última línea
            if linea_actual.strip():
                new_lines.append(linea_actual.strip())
        else:
            new_lines.append(line)
    
    return "\n".join(new_lines)


def es_titulo_o_instruccion(texto: str) -> bool:
    """Detecta si una línea parece ser un título o instrucción que necesita punto."""
    if not texto or len(texto) > 150:  # Muy largo para ser título
        return False
    
    # Líneas cortas que empiezan con mayúscula y no tienen verbo conjugado típico
    palabras = texto.split()
    if len(palabras) <= 12:  # Títulos suelen ser cortos
        # Verificar que empiece con mayúscula
        if palabras[0][0].isupper():
            # Verificar que no sea una oración completa típica
            verbos_comunes = {'es', 'son', 'está', 'están', 'tiene', 'tienen', 'debe', 'pueden', 'se'}
            if not any(palabra.lower() in verbos_comunes for palabra in palabras):
                return True
    
    return False


def detectar_indices_de_corte(texto: str):
    indices = []
    for match in SENTENCE_SPLIT_RE.finditer(texto):
        idx = match.start()
        fragmento = texto[max(0, idx - 30):idx + 1]
        # Ver si termina con abreviación
        if any(fragmento.endswith(abv) for abv in ABREVIACIONES):
            continue
        indices.append(idx)
    return indices


def dividir_en_frases(texto: str):
    """Devuelve lista de frases tras preprocesar."""
    if not texto.strip():
        return []
    
    texto_procesado = preprocess_text(texto)
    cortes = detectar_indices_de_corte(texto_procesado)

    if not cortes:
        frase_unica = texto_procesado.strip()
        return [frase_unica] if len(frase_unica) > 3 else []

    frases: List[str] = []
    inicio = 0
    
    for idx in cortes:
        fin = idx + 1  # incluir el signo de puntuación
        frase = texto_procesado[inicio:fin].strip()
        if frase and len(frase) > 3:  # Filtrar frases muy cortas
            frases.append(frase)
        inicio = fin
    
    # Procesar la última parte
    ultima = texto_procesado[inicio:].strip()
    if ultima and len(ultima) > 3:
        frases.append(ultima)
    
    # Filtro adicional: combinar artículos con su descripción
    frases_filtradas = []
    i = 0
    while i < len(frases):
        frase_actual = frases[i]
        
        # Verificar si es un artículo corto que debe combinarse con su descripción
        frase_limpia = frase_actual.strip()
        if (i + 1 < len(frases) and 
            any(pattern.match(frase_limpia) for pattern in STRUCTURAL_PATTERNS) and
            len(frase_limpia) < 25):  # Artículos cortos como "Art. 1." o "Art. 1 Definiciones."
            
            frase_siguiente = frases[i + 1]
            # Combinar solo si la siguiente frase no es otro artículo/capítulo
            if not any(pattern.match(frase_siguiente.strip()) for pattern in STRUCTURAL_PATTERNS):
                frase_combinada = frase_actual + " " + frase_siguiente
                frases_filtradas.append(frase_combinada)
                i += 2  # Saltar la siguiente frase ya que la combinamos
            else:
                frases_filtradas.append(frase_actual)
                i += 1
        # Si la frase es muy corta y no es estructural, combinar con la siguiente
        elif (len(frase_actual) < 20 and i + 1 < len(frases) and 
              not any(pattern.match(frase_actual) for pattern in STRUCTURAL_PATTERNS)):
            # Combinar con la siguiente frase
            frase_combinada = frase_actual + " " + frases[i + 1]
            frases_filtradas.append(frase_combinada)
            i += 2  # Saltar la siguiente frase ya que la combinamos
        else:
            frases_filtradas.append(frase_actual)
            i += 1
    
    return frases_filtradas


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Divide texto en frases considerando saltos de línea importantes.")
    parser.add_argument("archivo", nargs="?", help="Archivo de entrada. Si no se indica, lee de STDIN.")
    parser.add_argument("salida", nargs="?", help="Archivo de salida con frases enumeradas.")
    args = parser.parse_args()

    if args.archivo:
        with open(args.archivo, "r", encoding="utf-8", errors="replace") as f:
            contenido = f.read()
    else:
        contenido = sys.stdin.read()

    frases_result = dividir_en_frases(contenido)

    if args.salida:
        out = open(args.salida, "w", encoding="utf-8")
    else:
        out = sys.stdout

    for i, frase in enumerate(frases_result, 1):
        # Escribir solo la frase sin numeración para compatibilidad con el pipeline
        out.write(f"{frase}\n")

    if out is not sys.stdout:
        out.close()
