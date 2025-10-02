import os
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

def sparser():
    """
    Genera vectores TF-IDF sparse y extrae keywords de los chunks.

    Procesa todos los chunks y crea:
    - Vectores sparse (indices + values) para cada chunk
    - Top-10 keywords por chunk
    - Vectorizador TF-IDF serializado (joblib) para queries futuras
    - Keywords globales del corpus ordenadas por IDF
    """
    INPUT_FOLDER = "salidas_chunks"
    OUTPUT_FOLDER = "chunks_sparsed"
    VECTORIZER_PATH = os.path.join(OUTPUT_FOLDER, "tfidf_vectorizer.joblib")
    KEYWORDS_PATH = os.path.join(OUTPUT_FOLDER, "keywords_by_chunk.json")
    GLOBAL_KEYWORDS_PATH = os.path.join(OUTPUT_FOLDER, "keywords_globales.json")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    custom_stopwords = set([
        "the", "a", "an", "and", "or", "but", "if", "while", "because",
        "in", "on", "at", "to", "from", "by", "with", "about", "into",
        "over", "after", "before", "between", "during", "under", "above",
        "for", "of",
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "this", "that", "these", "those",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
        "my", "your", "his", "its", "our", "their",
        "mine", "yours", "hers", "ours", "theirs",
        "what", "which", "who", "whom", "whose",
        "when", "where", "why", "how",
        "not", "no", "yes"
    ])


    all_chunks = []
    file_chunk_map = []

    for filename in os.listdir(INPUT_FOLDER):
        if filename.endswith(".json"):
            path = os.path.join(INPUT_FOLDER, filename)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for chunk in data.get("chunks", []):
                    all_chunks.append(chunk["texto"])
                    file_chunk_map.append((filename, chunk["chunk_id"]))

    # Entrenar vectorizador TF-IDF en todo el corpus
    vectorizer = TfidfVectorizer(
        stop_words=list(custom_stopwords),
        max_df=0.8,  # Ignorar palabras que aparecen en >80% de documentos
        min_df=2     # Ignorar palabras que aparecen en <2 documentos
    )
    tfidf_matrix: csr_matrix = vectorizer.fit_transform(all_chunks)

    # Serializar vectorizador para usar en queries (mantiene vocabulario consistente)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    sparse_by_file = {}
    keywords_by_chunk = {}
    feature_names = vectorizer.get_feature_names_out()

    for i, (filename, chunk_id) in enumerate(file_chunk_map):
        row = tfidf_matrix.getrow(i)
        indices = row.indices.tolist()
        values = row.data.tolist()

        # Extraer top-10 keywords por TF-IDF score
        keywords = [(feature_names[idx], val) for idx, val in zip(indices, values)]
        keywords.sort(key=lambda x: x[1], reverse=True)
        keyword_list = [kw for kw, _ in keywords[:10]]

        if filename not in sparse_by_file:
            sparse_by_file[filename] = []

        sparse_by_file[filename].append({
            "chunk_id": chunk_id,
            "texto": all_chunks[i],
            "sparse_vector": {
                "indices": indices,
                "values": values
            },
            "embedding": []
        })

        keywords_by_chunk[f"{filename}::chunk_{chunk_id}"] = keyword_list

    for filename, chunks in sparse_by_file.items():
        output_path = os.path.join(OUTPUT_FOLDER, filename)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
                "total_chunks": len(chunks),
                "chunks": chunks
            }, f, ensure_ascii=False, indent=2)

    with open(KEYWORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(keywords_by_chunk, f, ensure_ascii=False, indent=2)

    # Keywords globales: top-100 palabras más discriminativas del corpus (según IDF)
    idf_scores = vectorizer.idf_
    global_keywords = {word: float(idf) for word, idf in zip(feature_names, idf_scores)}
    global_keywords_sorted = dict(sorted(global_keywords.items(), key=lambda item: item[1], reverse=True)[:100])

    with open(GLOBAL_KEYWORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(global_keywords_sorted, f, ensure_ascii=False, indent=2)

    print(f"✅ Vectores sparse generados en '{OUTPUT_FOLDER}'")
