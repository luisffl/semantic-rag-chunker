#!/usr/bin/env python3
"""
Sube chunks a Qdrant con soporte para modos híbrido (dense+sparse) o solo denso.

Uso:
    python qdrant_uploader.py my_collection              # Dense-only
    python qdrant_uploader.py my_collection --sparse     # Hybrid mode
"""
from qdrant_client import QdrantClient, models
import json
from pathlib import Path
import time
import argparse
import sys
from tqdm import tqdm

QDRANT_HOST = "https://79ce6d33-6114-45d1-bcc3-6920082ecab8.us-east4-0.gcp.cloud.qdrant.io"
API_KEY = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.sc99ZsCFmYib53e-5-MDHwqKV-kXO1dEmvFtUATLzj8'
FINAL_CHUNKS_FOLDER = Path("final_chunks")
BATCH_PAUSE = 0

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Sube chunks a Qdrant con vectores dense o hybrid (dense+sparse)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
    python qdrant_uploader.py mi_coleccion              # Solo dense
    python qdrant_uploader.py mi_coleccion --sparse     # Hybrid
    python qdrant_uploader.py mi_coleccion --batch-pause 25
        """
    )
    
    parser.add_argument('collection_name', type=str, help='Nombre de la colección Qdrant')
    parser.add_argument('--sparse', action='store_true', help='Modo híbrido (dense + sparse)')
    parser.add_argument('--no-sparse', action='store_true', help='Modo dense-only (explícito)')
    parser.add_argument('--batch-pause', type=int, default=BATCH_PAUSE, help='Pausa cada N chunks')
    parser.add_argument('--folder', type=str, default=str(FINAL_CHUNKS_FOLDER), help='Carpeta de chunks')

    args = parser.parse_args()

    if args.sparse and args.no-sparse:
        parser.error("No puedes usar --sparse y --no-sparse simultáneamente")

    use_sparse = args.sparse

    return args.collection_name, use_sparse, args.batch_pause, Path(args.folder)

def upload_chunks_sparse(client, collection_name, chunks, batch_pause):
    """
    Sube chunks en modo híbrido (dense + sparse vectors).

    El vector sparse se indexa como 'keywords' para búsquedas por TF-IDF.
    """
    print(f"🔄 Modo HÍBRIDO → Colección: {collection_name}")

    current_id = 0

    for i, chunk in enumerate(chunks, 1):
        try:
            dense_vector = chunk["dense_vector"]
            sparse_data = chunk["sparse_vector"]

            # Vector híbrido: dense principal + sparse para keywords
            vector_with_sparse = {
                "": dense_vector,
                "keywords": models.SparseVector(
                    indices=sparse_data['indices'],
                    values=sparse_data['values']
                )
            }

            # Excluir campos internos del payload
            payload_custom = {k: v for k, v in chunk.items()
                            if k not in ['dense_vector', 'sparse_vector', 'embedding', 'texto',
                                       '_keywords_source', '_original_length', '_enriched_length']
                            and v is not None}

            pageContent = chunk["texto"]

            client.upsert(
                collection_name=collection_name,
                points=[models.PointStruct(
                    id=current_id,
                    vector=vector_with_sparse,
                    payload={
                        "content": pageContent,
                        "metadata": payload_custom
                    }
                )]
            )

            current_id += 1
            print(f"✅ Chunk {current_id} (híbrido)")

            if batch_pause > 0 and current_id % batch_pause == 0:
                time.sleep(0.5)

        except KeyError as e:
            print(f"❌ Error en chunk {i}: Falta campo {e}")
            continue
        except Exception as e:
            print(f"❌ Error subiendo chunk {i}: {e}")
            continue

    return current_id

def upload_chunks_dense_only(client, collection_name, chunks, batch_pause):
    """
    Sube chunks en modo dense-only (solo vectores densos).

    Ideal para deployments serverless donde no se puede usar el vectorizador TF-IDF.
    """
    print(f"🔄 Modo DENSE-ONLY → Colección: {collection_name}")

    current_id = 0

    for i, chunk in tqdm(enumerate(chunks, 1), total=len(chunks), desc="Subiendo chunks"):
        try:
            dense_vector = chunk["dense_vector"]

            payload_custom = {k: v for k, v in chunk.items()
                            if k not in ['dense_vector', 'sparse_vector', 'embedding', 'texto',
                                       '_keywords_source', '_original_length', '_enriched_length']
                            and v is not None}

            pageContent = chunk["texto"]
            payload = chunk.get("payload", {})

            client.upsert(
                collection_name=collection_name,
                points=[models.PointStruct(
                    id=current_id,
                    vector=dense_vector,
                    payload={
                        "content": pageContent,
                        "metadata": payload
                    }
                )]
            )

            current_id += 1

        except KeyError as e:
            print(f"❌ Error en chunk {i}: Falta campo {e}")
            continue
        except Exception as e:
            print(f"❌ Error subiendo chunk {i}: {e}")
            continue

    return current_id

def main():
    # Parser de argumentos
    collection_name, use_sparse, batch_pause, chunks_folder = parse_arguments()
    
    print("🚀 QDRANT UPLOADER CONFIGURABLE")
    print("="*50)
    print(f"📋 Colección: {collection_name}")
    print(f"🔍 Modo: {'Híbrido (Dense + Sparse)' if use_sparse else 'Denso únicamente'}")
    print(f"📁 Carpeta: {chunks_folder}")
    print(f"⏱️  Pausa cada: {batch_pause} chunks {'(sin pausas)' if batch_pause == 0 else ''}")
    print("="*50)
    
    # Validar que la carpeta existe
    if not chunks_folder.exists():
        print(f"❌ Error: La carpeta {chunks_folder} no existe")
        sys.exit(1)
    
    # Conectar a Qdrant
    print("🔌 Conectando a Qdrant...")
    try:
        client = QdrantClient(url=QDRANT_HOST, api_key=API_KEY)
        print("✅ Conexión exitosa")
    except Exception as e:
        print(f"❌ Error conectando a Qdrant: {e}")
        sys.exit(1)
    
    # Buscar archivos JSON
    json_files = list(chunks_folder.glob("*.json"))
    if not json_files:
        print(f"❌ No se encontraron archivos JSON en {chunks_folder}")
        sys.exit(1)
    
    print(f"📄 Encontrados {len(json_files)} archivos JSON")
    
    # Procesar todos los chunks
    all_chunks = []
    total_files_processed = 0
    
    for json_file in json_files:
        try:
            print(f"📖 Leyendo: {json_file.name}")
            with open(json_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            
            if isinstance(chunks, list):
                all_chunks.extend(chunks)
                print(f"    ✅ {len(chunks)} chunks cargados")
                total_files_processed += 1
            else:
                print(f"    ⚠️  Formato inesperado en {json_file.name}")
                
        except Exception as e:
            print(f"    ❌ Error leyendo {json_file.name}: {e}")
            continue
    
    if not all_chunks:
        print("❌ No se pudieron cargar chunks válidos")
        sys.exit(1)
    
    print(f"\n📊 RESUMEN ANTES DEL UPLOAD:")
    print(f"    • Archivos procesados: {total_files_processed}")
    print(f"    • Total chunks: {len(all_chunks)}")
    print(f"    • Modo upload: {'Híbrido' if use_sparse else 'Denso'}")
    print(f"    • Velocidad: {'Máxima (sin pausas)' if batch_pause == 0 else f'Controlada ({batch_pause} chunks/pausa)'}")
    
    # Confirmar antes de subir
    try:
        confirm = input(f"\n¿Proceder con el upload a '{collection_name}'? (y/N): ").strip().lower()
        if confirm not in ['y', 'yes', 'sí', 'si']:
            print("❌ Upload cancelado por el usuario")
            sys.exit(0)
    except KeyboardInterrupt:
        print("\n❌ Upload cancelado")
        sys.exit(0)
    
    # Upload con lógica bifurcada
    print(f"\n🚀 Iniciando upload...")
    start_time = time.time()
    
    if use_sparse:
        total_uploaded = upload_chunks_sparse(client, collection_name, all_chunks, batch_pause)
    else:
        total_uploaded = upload_chunks_dense_only(client, collection_name, all_chunks, batch_pause)
    
    # Estadísticas finales
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n🎉 UPLOAD COMPLETADO!")
    print("="*50)
    print(f"✅ Chunks subidos: {total_uploaded}")
    print(f"⏱️  Tiempo total: {duration:.2f} segundos")
    print(f"📈 Velocidad: {total_uploaded/duration:.2f} chunks/segundo")
    print(f"🎯 Colección: {collection_name}")
    print(f"🔍 Modo: {'Híbrido (Dense + Sparse)' if use_sparse else 'Denso únicamente'}")
    print("="*50)

if __name__ == "__main__":
    main()