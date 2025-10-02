import os

paths_to_clean = ['salidas_frases','salidas_embeddings','salidas_chunks','final_chunks','chunks_sparsed']
extends_to_clean = ['.md','.jsonl','.json']
root_path = os.getcwd()

for path in paths_to_clean:
    current_path = os.path.join(root_path,path)
    for doc in os.listdir(current_path):
        if any(doc.endswith(ext) for ext in extends_to_clean): 
            os.remove(os.path.join(current_path,doc))