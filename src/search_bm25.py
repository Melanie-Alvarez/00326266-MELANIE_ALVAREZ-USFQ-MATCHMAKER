# src/search_bm25.py
import pickle
import numpy as np
from typing import List, Union, Dict, Any


def search_bm25(
    index_path: str,
    query: Union[str, List[str]],
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """
    Ejecuta una búsqueda BM25 sobre el índice guardado en `index_path`.

    Parámetros
    ----------
    index_path : str
        Ruta al archivo .pkl que contiene el índice BM25 y los perfiles.
    query : str | List[str]
        - Si es str: se preprocesa internamente con `preprocess_text`.
        - Si es List[str]: se asume que ya son tokens preprocesados (del LLM).
    top_k : int
        Número de profesores a devolver.

    Devuelve
    --------
    List[dict]
        Lista de resultados ordenados por score BM25 (descendente). Cada item contiene:
        - "prof_id"
        - "profile"
        - "score_bm25"
        - "explanation_bm25": {
              "matched_tokens": [top-10 tokens],
              "token_scores": {token: contribución_aprox},
              "evidence": {token: [titulos_de_publicaciones, ...]}
          }
    """

    # 1) Cargar índice y datos auxiliares
    with open(index_path, "rb") as f:
        data = pickle.load(f)

    bm25 = data["bm25"]
    profiles = data["profiles"]
    corpus_docs = data.get("corpus_docs", None)  # no lo usamos mucho ahora, pero lo dejamos por si acaso

    # 2) Asegurar que `query` termine siendo una lista de tokens
    if isinstance(query, list):
        tokens = query
    else:
        from text_preprocessing import preprocess_text
        tokens = preprocess_text(query)

    if not tokens:
        return []

    # 3) Scores BM25 para todos los documentos
    scores = bm25.get_scores(tokens)

    # 4) Ordenar índices según score (descendente) y tomar top_k
    top_idx = np.argsort(scores)[::-1][:top_k]

    results: List[Dict[str, Any]] = []

    for idx in top_idx:
        prof = profiles[idx]
        prof_id = prof.get("prof_id", f"prof_{idx:04d}")

        # -----------------------------
        #  EXPLICABILIDAD BM25
        # -----------------------------
        explanation: Dict[str, Any] = {}

        # (a) tokens del query que aparecen en este profesor
        raw_matched = [t for t in tokens if t in bm25.doc_freqs[idx]]

        # (b) contribución aproximada por token (idf * tf)
        token_scores_full: Dict[str, float] = {}
        for t in raw_matched:
            tf = bm25.doc_freqs[idx][t]            # frecuencia en este profesor
            idf = bm25.idf.get(t, 0.0)             # importancia global
            token_scores_full[t] = round(idf * tf, 3)

        # (c) quedarnos SOLO con el top-10 por contribución
        sorted_tokens = sorted(
            token_scores_full.items(),
            key=lambda kv: kv[1],
            reverse=True
        )
        top_tokens = [t for t, _ in sorted_tokens[:10]]
        token_scores = {t: token_scores_full[t] for t in top_tokens}

        explanation["matched_tokens"] = top_tokens
        explanation["token_scores"] = token_scores

        # (d) evidencia: títulos de publicaciones donde aparece cada token
        pub_evidence: Dict[str, List[str]] = {}
        scientific_production = prof.get("scientific_production", [])

        for t in top_tokens:
            titles_for_token: List[str] = []
            for pub in scientific_production:
                title = (pub.get("title") or "").strip()
                abstract = (pub.get("abstract") or "").strip()
                combined = (title + " " + abstract).lower()

                if t in combined and title:
                    if title not in titles_for_token:  # evitar duplicados
                        titles_for_token.append(title)

            pub_evidence[t] = titles_for_token

        explanation["evidence"] = pub_evidence

        # -----------------------------
        #  ARMAR ITEM FINAL
        # -----------------------------
        item = {
            "prof_id": prof_id,
            "profile": prof,
            "score_bm25": float(scores[idx]),
            "explanation_bm25": explanation,
        }

        results.append(item)

    return results
