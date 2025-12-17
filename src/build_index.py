# src/build_index.py
import pickle
from rank_bm25 import BM25Okapi

from utils import load_profiles
from text_preprocessing import preprocess_text, detect_language, strip_publication_metadata


def build_index():
    # 1) Cargar perfiles
    profiles = load_profiles("data/perfiles_pruebaaa.json")

    corpus = []        # lista de tokens por profesor (para BM25)
    corpus_docs = []   # textos crudos por profesor (para explicabilidad)
    languages = []     # idioma detectado por profesor (opcional)

    for prof in profiles:
        prof_docs_raw = []

        # ---------- Documento 1: áreas de interés ----------
        areas = " ".join(prof.get("areas_of_interest", []))
        if areas:
            prof_docs_raw.append(areas)

        # ---------- Documentos 2..n: publicaciones ----------
        for pub in prof.get("scientific_production", []):
            title = pub.get("title", "") or ""
            abstract = pub.get("abstract", "") or ""

            # 🔹 Limpiar metadatos de la parte del abstract
            abstract_clean = strip_publication_metadata(abstract)

            pub_text = f"{title} {abstract_clean}".strip()
            if pub_text:
                prof_docs_raw.append(pub_text)

        # Guardar documentos crudos (para poder explicar luego el match)
        corpus_docs.append(prof_docs_raw)

        # Si el profesor no tiene nada de texto, saltamos
        if not prof_docs_raw:
            corpus.append([])
            languages.append("en")  # valor por defecto
            continue

        # Texto combinado de ese profesor
        full_text = " ".join(prof_docs_raw)

        # Detectar idioma (aquí podrías reemplazar por tu API)
        lang = detect_language(full_text)
        languages.append(lang)

        # Preprocesar texto -> tokens limpios
        tokens = preprocess_text(full_text, lang=lang)
        corpus.append(tokens)

    # 2) Construir índice BM25 sobre el corpus tokenizado
    bm25 = BM25Okapi(corpus)

    # 3) Guardar índice + perfiles + docs en un pickle
    with open("data/index_bm25.pkl", "wb") as f:
        pickle.dump(
            {
                "bm25": bm25,
                "profiles": profiles,       # cada uno ya trae prof_id
                "corpus_docs": corpus_docs, # textos crudos por profesor
                "languages": languages,     # idioma detectado por profesor
            },
            f,
        )

    print("Índice BM25 generado ✔ con preprocesamiento mejorado")


if __name__ == "__main__":
    build_index()


