import cohere
from tqdm import tqdm
import json
import os
from pathlib import Path
import time
import voyageai
import re

# ✅ Sustituye por tu API key o usa variables de entorno
co = voyageai.Client("pa-CG3PYLpqJ9jO3lrvAAxrECOSVGN149tP-VLtL4YxzTS")


def cargar_frases(path):
    with open(path, "r", encoding="utf-8") as f:
        # return [json.loads(line) for line in f]
        return f.read().split("\n")

def obtener_embeddings_cohere(frases,doc_path):
    """Procesa las frases en lotes de 90 para respetar el límite de la API v2"""
    file_name = Path(os.path.basename(doc_path.replace(" ","_"))).with_suffix(".jsonl")
    file_name_path = os.path.join(os.getcwd(),'salidas_embeddings',file_name)
    embeddings = []
    batch_size = 999
    print(f"Frases totales: {len(frases)}")
    timer = 0
    # with tqdm(total=len(frases), desc="🔮 Embedding frases") as pbar:
    for i in tqdm(range(0, len(frases), batch_size), desc="🔮 Embedding frases"):
        batch = frases[i:i + batch_size]
        
        # Convertir cada frase al formato requerido por la API v2

        
        response = co.embed(
            texts=batch,
            output_dimension=1024,
        model="voyage-3.5"
        )
        
        embeddings = response.embeddings
        new_lines = []  
        for frase, embedding in zip(batch, embeddings):
            # Filtrar frases nulas o vacías
            if not frase or not frase.strip():
                continue
            new_lines.append(json.dumps(
            {
                "frase": frase,
                "tokens": co.count_tokens([frase], model="voyage-3.5"),
                "embedding": embedding
            },ensure_ascii=False))
                
        with open(file_name_path,"a",encoding="utf-8",buffering=1024*1024) as f:
                f.write("\n".join(new_lines))
                f.write("\n")
        timer += 1

        if timer == 8000:
            timer = 0
            time.sleep(1)
        # Pausa entre lotes para evitar rate limiting
       


def embedd_document(doc_path):
    frases_raw = cargar_frases(doc_path)
    # Filtrar frases nulas o vacías antes de obtener embeddings
    frases = [frase for frase in frases_raw if frase and frase.strip()]
    print(f"Frases originales: {len(frases_raw)}, Frases válidas: {len(frases)}")
    
    embeddings = obtener_embeddings_cohere(frases,doc_path)
    # procesar_y_guardar(frases, embeddings, doc_path)