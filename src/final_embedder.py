#!/usr/bin/env python3
"""
Genera embeddings densos (Voyage AI 3.5) para chunks enriquecidos.

Lee chunks de chunks_sparsed/, genera embeddings de 1024 dimensiones
y guarda en final_chunks/ listos para Qdrant.
"""

import json
import time
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Any
import math
import voyageai

co = voyageai.Client("pa-CG3PYLpqJ9jO3lrvAAxrECOSVGN149tP-VLtL4YxzTS")

RICH_CHUNKS_FOLDER = Path("chunks_sparsed")
OUTPUT_FOLDER = Path("final_chunks")
BATCH_SIZE = 900  # Voyage AI permite lotes grandes
DELAY_BETWEEN_BATCHES = 2
MAX_RETRIES = 3

def setup_folders():
    OUTPUT_FOLDER.mkdir(exist_ok=True)

def load_enriched_chunks(file_path: Path) -> List[Dict[Any, Any]]:
    """Carga chunks desde JSON y retorna lista de chunks."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        if not content.strip():
            return []

        chunks = json.loads(content)['chunks']

        if not isinstance(chunks, list):
            return []

        return chunks
    except Exception:
        return []

def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Genera embeddings en lotes usando Voyage AI.

    Implementa retry con backoff exponencial para manejar rate limits.
    """
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]

        success = False
        for attempt in range(MAX_RETRIES):
            try:
                response = co.embed(
                    texts=batch,
                    output_dimension=1024,
                    model="voyage-3.5"
                )

                batch_embeddings = response.embeddings
                all_embeddings.extend(batch_embeddings)
                success = True
                break

            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
                else:
                    # Si falla definitivamente, añadir embeddings vacíos
                    all_embeddings.extend([[0.0] * 1024] * len(batch))

    return all_embeddings

def process_chunks_file(file_path: Path):
    """
    Procesa un archivo de chunks y añade embeddings densos.

    Solo procesa chunks que no tienen 'dense_vector'.
    """
    chunks = load_enriched_chunks(file_path)
    if not chunks:
        return

    # Identificar chunks sin embeddings
    chunks_sin_embeddings = []
    chunks_indices = []

    for i, chunk in enumerate(chunks):
        if 'dense_vector' not in chunk or not chunk.get('dense_vector'):
            chunks_sin_embeddings.append(chunk)
            chunks_indices.append(i)

    if not chunks_sin_embeddings:
        return

    # Extraer textos para embeddear
    textos_para_embeds = []
    for chunk in chunks_sin_embeddings:
        texto = chunk.get('texto', '')
        if not texto:
            texto = "[Chunk sin contenido]"
        textos_para_embeds.append(texto)

    # Procesar en lotes
    total_batches = math.ceil(len(textos_para_embeds) / BATCH_SIZE)
    all_embeddings = []

    for batch_idx in range(total_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min((batch_idx + 1) * BATCH_SIZE, len(textos_para_embeds))
        batch_texts = textos_para_embeds[start_idx:end_idx]

        try:
            batch_embeddings = generate_embeddings_batch(batch_texts)
            all_embeddings.extend(batch_embeddings)

            if batch_idx < total_batches - 1:
                time.sleep(DELAY_BETWEEN_BATCHES)

        except Exception:
            return

    if len(all_embeddings) != len(chunks_sin_embeddings):
        return

    # Añadir embeddings a chunks originales
    for i, embedding in enumerate(all_embeddings):
        original_idx = chunks_indices[i]
        chunks[original_idx]['dense_vector'] = embedding

    # Guardar archivo actualizado
    output_file = OUTPUT_FOLDER / file_path.name

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
  

def main():
    if not RICH_CHUNKS_FOLDER.exists():
        print(f"❌ Error: La carpeta {RICH_CHUNKS_FOLDER} no existe")
        return

    setup_folders()

    # Excluir archivos de keywords (solo chunks)
    json_files = [f for f in RICH_CHUNKS_FOLDER.glob("*.json") if "keyword" not in f.name.lower()]

    if not json_files:
        print(f"❌ No se encontraron archivos JSON en {RICH_CHUNKS_FOLDER}")
        return

    processed_count = 0
    error_count = 0

    for json_file in tqdm(json_files, desc="Generando embeddings", unit="archivo"):
        try:
            process_chunks_file(json_file)
            processed_count += 1
        except Exception:
            error_count += 1

    print(f"\n✅ Embeddings generados: {processed_count} archivos")
    print(f"📁 Salida: {OUTPUT_FOLDER}/")

if __name__ == "__main__":
    main()