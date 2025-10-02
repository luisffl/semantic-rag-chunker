from pathlib import Path
import chardet
import os
import json
from google import genai
import time
from typing import Dict, List
import hashlib
import re
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

# Configurar el cliente de Gemini
# La API key se obtiene de la variable de entorno GEMINI_API_KEY
client = genai.Client()

base_path = Path("benchwork")
chunk_path = Path("chunks_sparsed")
output_folder = Path("rich_chunks")

# Crear la carpeta de salida si no existe
output_folder.mkdir(exist_ok=True)

def detect_encoding(file_path):
    """Detecta la codificación de un archivo"""
    with open(file_path, 'rb') as f:
        raw_data = f.read()
        result = chardet.detect(raw_data)
        return result['encoding']

def read_original_file(file_path):
    """Lee el archivo original detectando automáticamente la codificación"""
    try:
        encoding = detect_encoding(file_path)
        with open(file_path, 'r', encoding=encoding) as f:
            return f.read()
    except Exception as e:
        print(f"Error leyendo {file_path}: {e}")
        return None

def fix_encoding(text):
    """Intenta arreglar problemas comunes de codificación UTF-8/Latin-1"""
    if not isinstance(text, str):
        return text
    
    # Detectar si hay caracteres mal codificados comunes
    bad_patterns = [
        ('√≥', 'ó'),
        ('√≤', 'ò'),
        ('√®', 'è'),
        ('√©', 'é'),
        ('√†', 'à'),
        ('√≠', 'í'),
        ('√∫', 'ú'),
        ('√ß', 'ç'),
        ('√±', 'ñ'),
        ('‚Äô', "'"),
        ('‚Äú', '"'),
        ('‚Äù', '"'),
        ('¬∑', '·'),
        ('Ã³', 'ó'),
        ('Ã ', 'à'),
        ('Ã¨', 'è'),
        ('Ã©', 'é'),
        ('Ã­', 'í'),
        ('Ã²', 'ò'),
        ('Ãº', 'ú'),
        ('Ã§', 'ç'),
        ('Ã±', 'ñ')
    ]
    
    # Aplicar reemplazos
    fixed_text = text
    for bad, good in bad_patterns:
        fixed_text = fixed_text.replace(bad, good)
    
    return fixed_text

def generate_chunk_id(file_path: Path, chunk_index: int) -> str:
    """Genera un ID único para cada chunk"""
    # Crear un ID basado en el archivo y el índice del chunk
    base_string = f"{file_path.stem}_{chunk_index}"
    return hashlib.md5(base_string.encode()).hexdigest()[:16]

def generate_automatic_keywords(chunk_text: str, contribucio: str, document_metadata: dict) -> list:
    """Genera keywords automáticas cuando Gemini no las proporciona"""
    import re
    
    keywords = set()
    
    # Keywords basadas en el tipo de documento
    doc_type = document_metadata.get("tipus_document", "").lower()
    if "calendari" in doc_type:
        keywords.update(["calendari laboral", "festius", "horaris", "jornada", "vacances"])
    elif "decret" in doc_type:
        keywords.update(["decret", "normativa", "regulació", "disposició", "modificació"])
    elif "acord" in doc_type:
        keywords.update(["acord", "condicions treball", "personal", "drets laborals"])
    elif "conveni" in doc_type:
        keywords.update(["conveni col·lectiu", "negociació", "representació sindical"])
    
    # Keywords del ámbito personal
    ambito = document_metadata.get("ambito_personal", "").lower()
    if "funcionari" in ambito:
        keywords.update(["personal funcionari", "funcionaris", "carrera administrativa"])
    elif "laboral" in ambito:
        keywords.update(["personal laboral", "contracte laboral", "treballadors"])
    elif "interí" in ambito:
        keywords.update(["personal interí", "interinitat", "temporal"])
    
    # Keywords extraídas del texto del chunk (palabras importantes)
    important_words = re.findall(r'\b(?:permís|llicència|vacances|horari|jornada|retribució|complement|salari|festiu|calendari|brigade|personal|funcionari|laboral|dies|hores|setmanal|mensual|anual|dret|obligació|procediment|sol·licitud|aplicació|vigència|normativa|decret|llei|article|disposició|acord|conveni)\b', chunk_text.lower())
    keywords.update(important_words[:10])  # Máximo 10 palabras del texto
    
    # Keywords extraídas de la contribución
    if len(contribucio) > 10:
        contrib_words = re.findall(r'\b(?:estableix|regula|defineix|determina|fixa|aporta|especifica|detalla|clarifica|modifica|actualitza|deroga)\b', contribucio.lower())
        keywords.update([f"regulació {word}" for word in contrib_words[:3]])
    
    # Convertir a lista y limitar a 8 keywords
    keyword_list = list(keywords)[:8]
    
    # Si aún tenemos pocos keywords, añadir genéricos
    while len(keyword_list) < 5:
        generic_keywords = ["diputació girona", "administració pública", "recursos humans", "gestió personal", "condicions laborals"]
        for generic in generic_keywords:
            if generic not in keyword_list:
                keyword_list.append(generic)
                break
        if len(keyword_list) >= 5:
            break
    
    return keyword_list[:8]  # Máximo 8 keywords

def create_embedding_optimized_text(chunk_text: str, contribucio: str, document_metadata: dict, chunk_keywords: list = None) -> str:
    """Concatena metadata semántica + contribución contextual + texto original del chunk ÍNTEGRO"""
    
    # Crear metadata semántica concisa
    metadata_parts = []
    
    # Keywords como primer elemento para máxima importancia vectorial
    if chunk_keywords and len(chunk_keywords) > 0:
        clean_keywords = []
        for kw in chunk_keywords:
            if isinstance(kw, str) and len(kw.strip()) > 2:
                clean_keywords.append(kw.strip().lower())
        if clean_keywords:
            keywords_text = " ".join(clean_keywords)
            metadata_parts.append(f"KEYWORDS:{keywords_text}")
    
    # CONTRIBUCIÓN CONTEXTUAL: Resumen relevante para RAG
    if contribucio and len(contribucio.strip()) > 10:
        # Limpiar contribución y mantener máximo 150 caracteres
        clean_contribucio = contribucio.strip()
        if len(clean_contribucio) > 150:
            clean_contribucio = clean_contribucio[:147] + "..."
        metadata_parts.append(f"CONTEXT:{clean_contribucio}")
    
    # Metadata del documento (opcional, más compacto)
    if document_metadata.get("tipus_document") and len(metadata_parts) < 3:
        metadata_parts.append(f"TIPUS:{document_metadata['tipus_document']}")
    
    # TEXTO ORIGINAL COMPLETO - mantenido íntegro
    base_text = " ".join(metadata_parts) + " " + chunk_text if metadata_parts else chunk_text
    
    return base_text

def create_single_chunk_prompt(original_text: str, chunk_text: str, chunk_index: int) -> str:
    """Crea un prompt para procesar UN SOLO chunk"""
    # Limitar el tamaño del texto original si es muy largo (SOLO para el contexto)
    if len(original_text) > 15000:
        original_text = original_text[:15000] + "...[text truncat per longitud]"
    
    return f"""Ets un analista que extreu informació clau de documents jurídics per a un sistema RAG (Retrieval-Augmented Generation) que ajudarà empleats a consultar les seves condicions laborals.

⚠️ CRÍTICO: NO INVENTIS cap dada. Si no trobes informació específica al document, deixa el camp buit ("").

TASCA: Analitza aquest fragment específic i extreu keywords + metadades REALS del document.

Genera NOMÉS aquest JSON (sense explicacions):

{{
  "document_metadata": {{
    "titol": "",
    "tipus": "", 
    "autor": "",
    "data_vigor": "",
    "ambito": "",
    "tema": ""
  }},
  "chunk_analysis": {{
    "index": {chunk_index},
    "contribucio": "",
    "keywords": ["", "", "", "", ""]
  }}
}}

DOCUMENT COMPLET:
{original_text}

FRAGMENT A ANALITZAR:
{chunk_text}

INSTRUCCIONS RAG:
- NOMÉS informa el que apareix EXPLÍCITAMENT al document
- Si no trobes una dada específica → cadena buida ""  
- Keywords: 5 paraules REALS del contingut que ajudin empleats a trobar aquest fragment específic
- Contribucio: 1-2 frases explicant què aporta REALMENT aquest fragment (sense inventar)
- Inclou sinònims naturals: "vacances" → "permisos", "dies lliures" (només si són equivalents)
- Prioriza PRECISIÓ sobre completitud - millor buit que inventat

### INSTRUCCIONS DETALLADES I CRITERIS D'ANÀLISI ###

**Per a document_metadata:**
- **tipus_document**: Sigues precís. Un "Decret" no és el mateix que una "Instrucció".
- **data_vigor**: És la teva dada més important. Si un decret diu "entrarà en vigor el dia...", aquesta és la data. Si no, busca la data de publicació o l'any del títol. La seva precisió és essencial per a la jerarquia normativa.
- **ambito_personal**: Identifica clarament a qui afecta. Si un article exclou un col·lectiu, això és vital.
- **contingut_document**: Pensa com un arquitecte de sistemes RAG. Quina és la "raó de ser" d'aquest document dins del conjunt? Aporta un marc general? És una excepció a una norma?

**Per a chunks_analysis:**
- **contribucio_chunk**: Aquesta és la clau. No resumeixis el text. Respon a la pregunta: "Quina pregunta específica d'un empleat respon aquest fragment que cap altre fragment respon millor?". Utilitza un format telegràfic i estructurat.
  - Exemple DOLENT: "Aquest fragment parla dels permisos per naixement de fill."
  - Exemple EXCEL·LENT: "Estableix el permís per naixement de fill en 5 dies laborables continuats. Aclara que s'aplica també a parelles de fet."

- **paraules_clau_semantiques**: Aquesta és la teva arma secreta per al retriever. Pensa més enllà de les paraules del text.
  - Anticipa les consultes dels usuaris: Si el text diu "gratificacions per serveis extraordinaris", un usuari buscarà "hores extres". Inclou "hores extres".
  - Inclou sinònims i hiperònims: Si parla de "reducció de jornada per cura d'infant", afegeix "conciliació familiar", "permís de criança".
  - Identifica el col·lectiu: Si una regla és per a "funcionaris interins", afegeix "interins", "personal temporal".
  - Pensa en negatiu (anti-paraules clau): Si el text diu "aquesta norma NO s'aplica a personal laboral", podries incloure "exclusió personal laboral".
  - Genera entre 5 i 10 paraules clau molt potents.
### ANÀLISI ESTRATÈGIC PER A RAG (ATENCIÓ FOCALITZADA) ###
Per a cada fragment, identifica si pertany a una d'aquestes categories crítiques i enriqueix els metadatos amb precisió quirúrgica.

1.  **DADES TEMPORALS o VARIABLES (dies, jornades, imports):**
    *   **`contribucio_chunk`**: Especifica el valor exacte i el concepte. Si saps que és obsolet (p. ex., del 2008), indica-ho.
        *   *Exemple (Acord 2008):* "Establia la durada de les vacances en 23 dies laborables (normativa antiga)."
        *   *Exemple (Calendari 2025):* "Fixa la durada base de vacances en 22 dies laborables (normativa vigent)."
    *   **`paraules_clau_semantiques`**: Afegeix `"actualització [concepte]"` o `"històric [concepte]"`.

2.  **EXCEPCIONS o ÀMBITS D'APLICACIÓ:**
    *   **`contribucio_chunk`**: La teva frase ha de començar per l'exclusió o l'àmbit. És la dada més important.
        *   *Exemple:* "Exclou explícitament al personal interí del dret a bestretes."
    *   **`paraules_clau_semantiques`**: Afegeix `"exclusió [col·lectiu]"`, `"àmbit aplicació"`.

3.  **REGLES DE CÀLCUL o CONDICIONALS:**
    *   **`contribucio_chunk`**: Resumeix la fórmula o la condició.
        *   *Exemple:* "Defineix els trams acumulatius per a dies addicionals de vacances per antiguitat (1 dia als 5, 15, 20 i 25 anys)."
    *   **`paraules_clau_semantiques`**: Afegeix `"càlcul [concepte]"`, `"requisits"`, `"condicions"`.

4.  **CONCEPTES MÚLTIPLES (p.ex., tipus d'excedència):**
    *   **`contribucio_chunk`**: Diferencia'ls pel seu tret clau en una sola frase.
        *   *Exemple:* "Regula l'excedència per servei en sector públic (sense límit) i per incompatibilitat (límit 12 mesos)."
    *   **`paraules_clau_semantiques`**: Afegeix `"tipus de [concepte]"`, `"diferències [concepte]"`.
El teu èxit es mesurarà per la precisió, la densitat semàntica i la utilitat directa de les teves metadades per al sistema RAG. 

RECORDATORI FINAL: Genera només JSON vàlid. No usis cometes dobles dins dels valors de text - substitueix-les per apostrofs simples ('). Assegura't que totes les claus i arrays estiguin correctament tancades.

Procedeix."""

def process_file_with_single_call(original_file_path: Path, chunk_file_path: Path, output_file_path: Path):
    """Procesa todos los chunks de un archivo con una sola llamada a Gemini"""
    print(f"Procesando: {original_file_path.name}")
    
    # Leer el texto original
    original_text = read_original_file(original_file_path)
    if original_text is None:
        print(f"No se pudo leer el archivo original: {original_file_path}")
        return
    
    # Leer los chunks - manejo robusto de codificación
    chunks_data = None
    encodings_to_try = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']
    
    for encoding in encodings_to_try:
        try:
            with open(chunk_file_path, "r", encoding=encoding) as f:
                chunks_data = json.load(f)
                print(f"  Chunks leídos exitosamente con {encoding}")
                break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        except Exception as e:
            print(f"Error inesperado con {encoding}: {e}")
            continue
    
    if chunks_data is None:
        # Último intento con chardet
        try:
            detected_encoding = detect_encoding(chunk_file_path)
            print(f"  Intentando con codificación detectada: {detected_encoding}")
            with open(chunk_file_path, "r", encoding=detected_encoding) as f:
                chunks_data = json.load(f)
        except Exception as e:
            print(f"Error leyendo chunks de {chunk_file_path}: {e}")
            return
    
    # Extraer textos de todos los chunks (para enviar a Gemini)
    chunks_texts_for_api = []
    original_chunks = []  # Guardar referencias a los chunks originales
    
    for chunk in chunks_data["chunks"]:
        # Guardar el chunk original
        original_chunks.append(chunk)
        
        # Extraer texto para la API
        if isinstance(chunk, str):
            chunk_text = chunk
        elif isinstance(chunk, dict):
            chunk_text = chunk.get("text", chunk.get("content", str(chunk)))
        else:
            chunk_text = str(chunk)
        
        # Solo arreglar encoding para enviar a la API, no para guardar
        chunk_text_fixed = fix_encoding(chunk_text)
        chunks_texts_for_api.append(chunk_text_fixed)
    
    total_chunks = len(chunks_texts_for_api)
    
    # Sistema de lotes adaptativos con retry decreciente
    BATCH_SIZES = [100, 80, 60, 40, 30, 20, 10]  # Tamaños decrecientes para retry
    INITIAL_BATCH_SIZE = 100  # Empezamos siempre con 100
    
    if total_chunks > 1:  # Si hay más de 1 chunk, usar sistema de lotes
        print(f"  🔄 Procesando {total_chunks} chunks con sistema adaptativo (empezando con {INITIAL_BATCH_SIZE} chunks por lote)...")
        
        # Procesar en lotes adaptativos
        all_chunk_analyses = {}
        current_position = 0
        batch_num = 0
        
        while current_position < total_chunks:
            batch_num += 1
            remaining_chunks = total_chunks - current_position
            
            # Intentar con diferentes tamaños de lote (retry adaptativo)
            batch_success = False
            
            for attempt, batch_size in enumerate(BATCH_SIZES, 1):
                # No intentar con un lote más grande que los chunks restantes
                effective_batch_size = min(batch_size, remaining_chunks)
                
                batch_end = current_position + effective_batch_size
                batch_chunks = chunks_texts_for_api[current_position:batch_end]
                
                print(f"    📦 Lote {batch_num} (intento {attempt}): chunks {current_position}-{batch_end-1} ({effective_batch_size} chunks)")
                
                try:
                    batch_prompt = create_batch_prompt(original_text, batch_chunks)
                    
                    print(f"      📡 Enviando lote {batch_num} a Gemini...")
                    response = client.models.generate_content(
                        model="gemini-2.5-pro",
                        contents=batch_prompt
                    )
                    
                    # DEBUG: Mostrar respuesta del lote
                    raw_batch_response = response.text.strip()
                    print(f"      📥 Respuesta lote {batch_num} (primeros 300 chars):")
                    print(f"         {raw_batch_response[:300]}...")
                    
                    # Procesar respuesta del lote (usando el mismo código de limpieza)
                    response_text = raw_batch_response
                    response_text = response_text.replace('\\\\', '\\')
                    response_text = response_text.replace('\\"', '"')
                    response_text = response_text.replace('\\n', ' ')
                    response_text = response_text.replace('\n', ' ')
                    response_text = response_text.replace('\r', ' ')
                    response_text = response_text.replace('\t', ' ')
                    
                    if '{' in response_text:
                        start = response_text.find('{')
                        end = response_text.rfind('}') + 1
                        response_text = response_text[start:end]
                        print(f"      ✂️  JSON lote extraído: {len(response_text)} chars")
                    
                    batch_result = json.loads(response_text)
                    print(f"      ✅ Lote {batch_num} parseado: {list(batch_result.keys())}")
                    
                    # Añadir análisis del lote al resultado global (ajustando índices)
                    if "chunks_analysis" in batch_result:
                        for analysis in batch_result["chunks_analysis"]:
                            global_index = current_position + analysis["index"]
                            all_chunk_analyses[global_index] = {
                                "contribucio": analysis.get("contribucio", analysis.get("contribucio_chunk", "Anàlisi no disponible")),
                                "keywords": analysis.get("keywords", analysis.get("paraules_clau_semantiques", []))
                            }
                    
                    print(f"    ✅ Lote {batch_num} exitoso con {effective_batch_size} chunks: {len(batch_result.get('chunks_analysis', []))} análisis")
                    
                    # Avanzar posición y marcar como exitoso
                    current_position = batch_end
                    batch_success = True
                    break  # Salir del loop de retry - el lote funcionó
                    
                except Exception as batch_error:
                    print(f"    ⚠️  Intento {attempt} falló con {effective_batch_size} chunks: {batch_error}")
                    
                    # Si es el último intento, completar con análisis por defecto
                    if attempt == len(BATCH_SIZES):
                        print(f"    ❌ Todos los intentos fallaron para lote {batch_num}")
                        for i in range(current_position, batch_end):
                            all_chunk_analyses[i] = f"Anàlisi no disponible - error en lote {batch_num}"
                        current_position = batch_end
                        batch_success = True  # Para continuar con el siguiente lote
                    else:
                        print(f"    🔄 Reintentando con {BATCH_SIZES[attempt]} chunks...")
                        time.sleep(1)  # Breve pausa antes del retry
            
            if not batch_success:
                print(f"    ❌ Error crítico en lote {batch_num} - abortando procesamiento")
                break
        
        # Crear resultado final combinando todos los lotes adaptativos
        result = {
            "metadata": {
                "titol_document": original_file_path.stem.replace('_', ' '),
                "tipus_document": "Document processat amb sistema adaptatiu",
                "data_publicacio": None,
                "data_vigor": None,
                "autor": "Diputació de Girona",
                "tema_principal": "Altres"
            },
            "chunks_analysis": [
                {"index": i, "contribucio": all_chunk_analyses.get(i, {}).get("contribucio", "Anàlisi no disponible"), "keywords": all_chunk_analyses.get(i, {}).get("keywords", [])}
                for i in range(total_chunks)
            ]
        }
        
        print(f"  ✅ Procesamiento adaptativo completado: {len(result['chunks_analysis'])} análisis generados")
        
    else:
        # Caso especial: solo 1 chunk - usar llamada directa optimizada
        print(f"  📝 Procesando 1 chunk con llamada directa optimizada...")
        
        # Crear prompt combinado
        batch_prompt = create_batch_prompt(original_text, chunks_texts_for_api)
        
        # Hacer UNA SOLA llamada a Gemini
        try:
            print(f"  📡 Enviando prompt a Gemini (chars: {len(batch_prompt)})...")
            response = client.models.generate_content(
                model="gemini-2.5-pro",
                contents=batch_prompt
            )
            
            # DEBUG: Mostrar respuesta completa de Gemini
            raw_response = response.text.strip()
            print(f"  📥 RESPUESTA GEMINI (primeros 500 chars):")
            print(f"     {raw_response[:500]}...")
            print(f"  📏 Longitud total respuesta: {len(raw_response)} caracteres")
            
            # Limpiar la respuesta de posibles problemas
            response_text = raw_response
            
            # Eliminar cualquier texto antes o después del JSON
            if '{' in response_text:
                start = response_text.find('{')
                end = response_text.rfind('}') + 1
                response_text = response_text[start:end]
                print(f"  ✂️  JSON extraído (chars {start}-{end}): {len(response_text)} caracteres")
            else:
                print(f"  ❌ No se encontró JSON válido en la respuesta")
            
            # Intentar parsear JSON - si falla, usar ast.literal_eval como fallback
            try:
                result = json.loads(response_text)
                print(f"  ✅ JSON parseado exitosamente")
                print(f"  🔍 Claves principales: {list(result.keys())}")
                
                # DEBUG: Mostrar metadatos del documento
                doc_meta = result.get("document_metadata", {})
                if doc_meta:
                    print(f"  📋 Metadata documento:")
                    for key, value in doc_meta.items():
                        print(f"      {key}: {value}")
                
                # DEBUG: Mostrar cuántos análisis de chunks hay
                chunks_analysis = result.get("chunks_analysis", [])
                print(f"  📊 Análisis de chunks encontrados: {len(chunks_analysis)}")
                if len(chunks_analysis) > 0:
                    print(f"  📝 Ejemplo primer análisis:")
                    first_analysis = chunks_analysis[0]
                    print(f"      index: {first_analysis.get('index', 'N/A')}")
                    print(f"      contribucio: {first_analysis.get('contribucio', first_analysis.get('contribucio_chunk', 'N/A'))[:100]}...")
                    print(f"      keywords: {first_analysis.get('paraules_clau_semantiques', [])}")
                
            except json.JSONDecodeError:
                # Intentar arreglar problemas comunes y parsear de nuevo
                try:
                    # Reemplazar saltos de línea y caracteres problemáticos
                    cleaned_text = response_text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
                    
                    # Intentar de nuevo
                    result = json.loads(cleaned_text)
                except json.JSONDecodeError:
                    # Último intento: usar eval (peligroso pero como último recurso)
                    try:
                        import ast
                        # Reemplazar comillas problemáticas y intentar eval
                        cleaned_text = response_text.replace("'", '"')
                        result = ast.literal_eval(cleaned_text)
                    except:
                        # Si todo falla, usar estructura por defecto
                        raise json.JSONDecodeError("No se pudo parsear el JSON", response_text, 0)
            
        except json.JSONDecodeError as e:
            print(f"Error parseando JSON: {e}")
            print(f"Primeros 500 caracteres de la respuesta: {response_text[:500]}...")
            print(f"Últimos 200 caracteres: ...{response_text[-200:]}")
            
            # Usar el mismo código de recuperación que está más abajo
            result = {
                "metadata": {
                    "titol_document": None,
                    "tipus_document": None,
                    "data_publicacio": None,
                    "data_vigor": None,
                    "autor": None,
                    "tema_principal": None
                },
                "chunks_analysis": [{"index": i, "contribucio": "Anàlisi no disponible - error JSON", "keywords": []} 
                                  for i in range(len(chunks_texts_for_api))]
            }
            
        except Exception as e:
            print(f"Error llamando a Gemini: {e}")
            result = {
                "metadata": {
                    "titol_document": None,
                    "tipus_document": None,
                    "data_publicacio": None,
                    "data_vigor": None,
                    "autor": None,
                    "tema_principal": None
                },
                "chunks_analysis": [{"index": i, "contribucio": "Anàlisi no disponible - error API", "keywords": []} 
                                  for i in range(len(chunks_texts_for_api))]
            }
    
    # Procesar resultados (común para ambos casos) - NUEVO FORMATO SIMPLIFICADO
    try:
        document_metadata = result.get("document_metadata", {})
        chunks_analysis_list = result.get("chunks_analysis", [])
        
        # DEBUG: Mostrar análisis detallado antes de convertir a dict
        print(f"  🔍 DEBUG CHUNKS_ANALYSIS RAW:")
        print(f"      • Cantidad de análisis: {len(chunks_analysis_list)}")
        for i, analysis in enumerate(chunks_analysis_list[:3]):  # Solo primeros 3
            print(f"      • Análisis {i}: {analysis}")
            # Verificar si tiene keywords en el nuevo formato
            keywords_found = analysis.get("keywords", [])
            if keywords_found:
                print(f"        ✅ Keywords encontradas: {keywords_found}")
            else:
                print(f"        ⚠️  Sin keywords en análisis {i}")
        
        chunks_analysis = {item["index"]: item for item in chunks_analysis_list}
        print(f"  🔍 Chunks analysis dict keys: {list(chunks_analysis.keys())}")
        
    except Exception as e:
        print(f"Error en procesamiento de resultados: {e}")
        document_metadata = {}
        chunks_analysis = {}
    
    # Crear lista plana de chunks enriquecidos
    enriched_chunks = []
    
    # Actualizar cada chunk con su metadata (PRESERVANDO EL TEXTO ORIGINAL Y SPARSE)
    for i, original_chunk in enumerate(original_chunks):
        # Extraer el texto original
        if isinstance(original_chunk, str):
            chunk_text = original_chunk
            # Si no es dict, crear estructura básica preservando solo el texto
            enriched_chunk = {"text": chunk_text}
        elif isinstance(original_chunk, dict):
            chunk_text = original_chunk.get("text", original_chunk.get("texto", str(original_chunk)))
            # PRESERVAR COMPLETAMENTE el chunk original (incluye sparse, keywords, tf-idf, etc.)
            enriched_chunk = original_chunk.copy()
        else:
            chunk_text = str(original_chunk)
            enriched_chunk = {"text": chunk_text}
        
        # Obtener análisis del chunk (contribución + keywords semánticas) - NUEVO FORMATO
        chunk_analysis = chunks_analysis.get(i, {})
        contribucio = chunk_analysis.get("contribucio", chunk_analysis.get("contribucio_chunk", "Anàlisi no disponible"))
        semantic_keywords = chunk_analysis.get("keywords", chunk_analysis.get("paraules_clau_semantiques", []))
        
        # DEBUG: Mostrar análisis detallado para primeros chunks
        if i < 3:
            print(f"  🔍 ANÁLISIS CHUNK {i} RAW:")
            print(f"      chunk_analysis completo: {chunk_analysis}")
            print(f"      contribucio extraída: {contribucio}")
            print(f"      keywords extraídas: {semantic_keywords}")
        
        # ENFOQUE HÍBRIDO: Primero intentar keywords de Gemini
        if isinstance(semantic_keywords, list) and len(semantic_keywords) > 0:
            if i < 3:
                print(f"      ✅ Keywords de Gemini encontradas: {semantic_keywords}")
            keywords_source = "gemini"
        else:
            if i < 3:
                print(f"      ⚠️  Keywords vacías de Gemini, usando fallback...")
            semantic_keywords = generate_automatic_keywords(chunk_text, contribucio, document_metadata)
            if i < 3:
                print(f"      🔧 Keywords automáticas generadas: {semantic_keywords}")
            keywords_source = "automatic"
        
        # Crear texto optimizado para embedding
        texto_enriquecido = create_embedding_optimized_text(
            chunk_text, 
            contribucio, 
            document_metadata,
            semantic_keywords
        )
        
        # DEBUG: Mostrar enriquecimiento para algunos chunks
        if i < 3:  # Solo los primeros 3 chunks para no spam
            print(f"  🔧 DEBUG CHUNK {i}:")
            print(f"      Original: {chunk_text[:100]}...")
            print(f"      Contribució: {contribucio[:100]}...")
            print(f"      Keywords: {semantic_keywords}")
            print(f"      Enriquecido: {texto_enriquecido[:200]}...")
            print(f"      Longitud original: {len(chunk_text)} → Enriquecido: {len(texto_enriquecido)}")
        
        # SOLO actualizar el campo texto - TODO va embedido en el string
        enriched_chunk.update({
            "texto": texto_enriquecido,  # TODO: optimizado para dot product como STRING único
            "id": generate_chunk_id(original_file_path, i),
            "fitxer_origen": original_file_path.name,
            "index_bloc": i + 1,
            "total_blocs": total_chunks,
            "_keywords_source": keywords_source,  # Para debugging
            "_original_length": len(chunk_text),
            "_enriched_length": len(texto_enriquecido)
        })
        
        # NO añadir campos de metadata separados - todo va en el texto
        
        enriched_chunks.append(enriched_chunk)
    
    # Guardar como lista plana - FORZAR UTF-8 y arreglar encoding si es necesario
    # Si los chunks se leyeron con latin-1 pero contienen UTF-8, arreglar
    for chunk in enriched_chunks:
        # Arreglar encoding para texto optimizado
        if 'texto' in chunk and 'Ã' in chunk['texto']:  # Indicador de doble codificación
            try:
                # El texto está en UTF-8 pero se leyó como Latin-1
                chunk['texto'] = chunk['texto'].encode('latin-1').decode('utf-8')
            except:
                pass  # Si falla, dejar como está
        
        # Arreglar encoding para texto completo también
        if 'texto_completo' in chunk and 'Ã' in chunk['texto_completo']:
            try:
                chunk['texto_completo'] = chunk['texto_completo'].encode('latin-1').decode('utf-8')
            except:
                pass
    
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(enriched_chunks, f, ensure_ascii=False, indent=2)
    
    print(f"  💾 Guardado: {output_file_path}")
    print(f"  📊 RESUMEN FINAL:")
    print(f"      • Chunks procesados: {len(enriched_chunks)}")
    print(f"      • Archivo tamaño: {output_file_path.stat().st_size / 1024:.1f} KB")
    
    # VERIFICACIÓN HÍBRIDA POST-PROCESAMIENTO
    failed_chunks = []
    successful_chunks = 0
    gemini_keywords_count = 0
    automatic_keywords_count = 0
    
    for i, chunk in enumerate(enriched_chunks):
        original_length = chunk.get("_original_length", 0)
        enriched_length = chunk.get("_enriched_length", 0)
        keywords_source = chunk.get("_keywords_source", "unknown")
        
        # Verificar si el enriquecimiento funcionó
        length_increase = enriched_length - original_length
        
        if length_increase < 30:  # Menos de 30 caracteres añadidos = falló
            failed_chunks.append(i)
            print(f"      ❌ Chunk {i}: Falló enriquecimiento (solo +{length_increase} chars)")
        else:
            successful_chunks += 1
            
        if keywords_source == "gemini":
            gemini_keywords_count += 1
        elif keywords_source == "automatic":
            automatic_keywords_count += 1
    
    print(f"  📊 REPORTE FINAL HÍBRIDO:")
    print(f"      • Chunks exitosos: {successful_chunks}/{len(enriched_chunks)}")
    print(f"      • Keywords de Gemini: {gemini_keywords_count}")
    print(f"      • Keywords automáticas: {automatic_keywords_count}")
    print(f"      • Chunks que fallaron: {len(failed_chunks)}")
    
    # RE-PROCESAR chunks fallidos con keywords manuales mejoradas
    if failed_chunks:
        print(f"  🔄 RE-PROCESANDO {len(failed_chunks)} chunks fallidos...")
        for chunk_idx in failed_chunks:
            chunk = enriched_chunks[chunk_idx]
            original_text = chunks_texts_for_api[chunk_idx] if chunk_idx < len(chunks_texts_for_api) else ""
            
            # Generar keywords mejoradas para chunks fallidos
            enhanced_keywords = generate_automatic_keywords(original_text, "Enriquecimiento manual per fallada", document_metadata)
            enhanced_keywords.extend(["recuperació informació", "consulta rag", "contingut rellevant"])
            enhanced_keywords = list(set(enhanced_keywords))[:8]  # Eliminar duplicados, máximo 8
            
            # Re-enriquecer el chunk
            enhanced_text = create_embedding_optimized_text(
                original_text,
                "Fragment reprocessat amb metadades millorades per optimitzar la recuperació semàntica",
                document_metadata,
                enhanced_keywords
            )
            
            # Actualizar el chunk
            chunk["texto"] = enhanced_text
            chunk["_keywords_source"] = "enhanced_manual"
            chunk["_enriched_length"] = len(enhanced_text)
            
            print(f"      ✅ Chunk {chunk_idx} re-enriquecido: {len(original_text)} → {len(enhanced_text)} chars")
    
    # Estadística final
    avg_increase = sum(chunk.get("_enriched_length", 0) - chunk.get("_original_length", 0) for chunk in enriched_chunks) / len(enriched_chunks) if enriched_chunks else 0
    print(f"  📈 Increment mitjà per chunk: +{avg_increase:.1f} caracteres")

# Procesamiento principal
print("Iniciando procesamiento de chunks...")

for folder in base_path.iterdir():
    if folder.is_dir():
        for file in folder.iterdir():
            if file.is_file():
                # Generar nombres de archivos
                chunk_file_name = file.stem + "_chunks"
                chunk_file = chunk_path / f"{chunk_file_name}.json"
                
                # Verificar que el archivo de chunks existe
                if not chunk_file.exists():
                    print(f"Archivo de chunks no encontrado: {chunk_file}")
                    continue
                
                # Generar nombre del archivo de salida
                output_file_name = file.stem + "_enriched.json"
                output_file = output_folder / output_file_name
                
                # Procesar el archivo
                try:
                    process_file_with_single_call(file, chunk_file, output_file)
                except Exception as e:
                    print(f"Error procesando {file.name}: {e}")

print("Procesamiento completado!")