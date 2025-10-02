import subprocess
import time
from pathlib import Path
import os
import sys
from generate_embeddings import embedd_document
from tqdm import tqdm
from sparser import sparser
main_source = os.path.join(os.getcwd(), "benchwork")
output_folder_phrases = os.path.join(os.getcwd(), "salidas_frases")
output_folder_embedds = os.path.join(os.getcwd(), "salidas_embeddings")
output_folder_chunks = os.path.join(os.getcwd(), "salidas_chunks")

print("🧭🔍 Explorando carpetas fuente...")

# folders = os.listdir(main_source)
# for fold in folders:
#     print(f"📂📦 Procesando carpeta: {fold}")
#     files = os.listdir(os.path.join(main_source, fold))
#     for file in files:
#         print(f"🪄✂️ Dividiendo en frases: {file}")
#         c_param = Path(os.path.join(main_source, fold, file)).resolve()
#         salida = Path(os.path.join(output_folder_phrases, file)).resolve()
        
#         # Usar phrase_splitter.py en lugar del ejecutable de C
#         resultado = subprocess.run(
#             ["python", "phrase_splitter.py", str(c_param), str(salida)],
#             capture_output=True,
#             text=True
#         )
        
#         if resultado.returncode == 0:
#             print(f"✅ Frases divididas correctamente para: {file}")
#         else:
#             print(f"❌ Error dividiendo frases para: {file}")
#             if resultado.stderr:
#                 print(f"Error: {resultado.stderr}")
        
#         if resultado.stdout:
#             print(resultado.stdout)

# print("🧠💥 Iniciando proceso de embedding...")


files_to_embed = [ os.path.join(output_folder_phrases, file) for file in os.listdir(output_folder_phrases)]
print(len(files_to_embed))
for file in files_to_embed:
    print(f"📌🧬 Archivo a embeddir: {file}")
    # embedd_document(file)

files_to_chunk = [
os.path.join(output_folder_embedds, f)
for f in os.listdir(output_folder_embedds)
if f.endswith(".jsonl")  # nos aseguramos que son los JSONL
]

# for file in files_to_chunk:
#     sanitized_path = Path(file).resolve()
#     print(f"⚙️🐉 Iniciando chunking para: {sanitized_path}")
#     result = subprocess.run(["chunk_builder.exe", str(sanitized_path)], capture_output=True, text=True)

#     if result.returncode == 0:
#         print(f"🎉📚 Chunking finalizado con éxito para: {sanitized_path}")
#     else:
#         print(f"💀🚫 Error en chunking de: {sanitized_path}")
#         if result.stderr:
#             print(result.stderr)

# print("🏁✨ ¡Proceso completo! Todos los archivos han sido procesados. 🌌🛸")

  

files_to_chunk =  [os.path.join(output_folder_embedds,file) for file in os.listdir(output_folder_embedds)]
print("INICIANDO CHUKNKING")
# for file in tqdm(files_to_chunk, desc="⚙️ Chunking archivos", unit="file"):

#     # print(f"CHUNKEANDO ARCHIVO ")
#     sanitized_path = Path(file).resolve()
#     # result = subprocess.run(["chunk_builder.exe",str(sanitized_path)],capture_output=True)
#     if result.returncode == 0:
#         tqdm.write(f"🎉 OK: {sanitized_path.name}")
#     else:
#         tqdm.write(f"💀 ERROR: {sanitized_path.name}")
print("=========FINALIZADO PROCESO CHUNKING================")
print("=========PROCESO SPARCING================")
# sparsing = subprocess.run(["sparser.py"],capture_output=True)
sparser()
print("=========FIN SPARCING================")
print("=========FINAL EMBEDING================")
subprocess.run([sys.executable, str(Path("final_embedder.py").resolve())],
               capture_output=True, text=True)

# Qdrant uploader (con argumentos)
subprocess.run([sys.executable, str(Path("qdrant_uploader.py").resolve()),
                "nick_saraev_consultant", "--sparse"],
               capture_output=True, text=True)

# # Ejecutar sparser como módulo directo
# try:
#     import sparser
#     print("✅ Sparcing completado")
# except Exception as e:
#     print(f"❌ Error en sparcing: {e}")

# print("=========FINALIZADO SPARCING================")
# print("=========COMENZANDO PROCESO ENRIQUECIMIENTO DE CHUNKS================")

# # Ejecutar chunk_richer_batched directamente
# try:  
#     from chunk_richer_batched import main as enrich_chunks
#     enrich_chunks()
#     print("✅ Enriquecimiento completado")
# except Exception as e:
#     print(f"❌ Error en enriquecimiento: {e}")

# print("=========FINALIZDO PROCESO ENRIQUECIMIENTO DE CHUNKS================")
# print("=========COMENZANDO PROCESO EMBEDDING FINAL================")

# # Ejecutar final_embedder directamente
# try:
#     from final_embedder import main as final_embed  
#     final_embed()
#     print("✅ Embedding final completado")
# except Exception as e:
#     print(f"❌ Error en embedding final: {e}")

# print("=========FINALIZANDO PROCESO EMBEDDING FINAL================")
# print("=========DESPLEGANDO EN QDRANT FINAL================")

# # Ejecutar qdrant_uploader directamente
# try:
#     sys.argv = ["qdrant_uploader.py", "diputacio_voyage_ai"]
#     from qdrant_uploader import main as upload_to_qdrant
#     upload_to_qdrant()
#     print("✅ Upload a Qdrant completado")
# except Exception as e:
#     print(f"❌ Error en upload a Qdrant: {e}")

# print("=========FINALIZANDO PROCESO QDRANT================")
# print(f"🎉✨ FINAL; PIPELINE ACABADO! :)")
