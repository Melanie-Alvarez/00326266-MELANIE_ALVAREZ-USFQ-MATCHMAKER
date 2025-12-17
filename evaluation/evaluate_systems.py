import json
import math
from pathlib import Path
from typing import Dict, List, Tuple


# =========================
# Métricas IR
# =========================

def precision_at_k(ranked_list: List[str], relevant_bin: Dict[str, int], k: int) -> float:
    """Precision@K con relevancia binaria (>=1 se considera relevante)."""
    if k == 0:
        return 0.0
    top_k = ranked_list[:k]
    rel_in_topk = sum(1 for doc_id in top_k if relevant_bin.get(doc_id, 0) >= 1)
    return rel_in_topk / k


def recall_at_k(ranked_list: List[str], relevant_bin: Dict[str, int], k: int) -> float:
    """Recall@K con relevancia binaria."""
    total_rel = sum(1 for v in relevant_bin.values() if v >= 1)
    if total_rel == 0:
        return 0.0
    top_k = ranked_list[:k]
    rel_in_topk = sum(1 for doc_id in top_k if relevant_bin.get(doc_id, 0) >= 1)
    return rel_in_topk / total_rel


def reciprocal_rank(ranked_list: List[str], relevant_bin: Dict[str, int]) -> float:
    """Reciprocal Rank con relevancia binaria (primer relevante)."""
    for idx, doc_id in enumerate(ranked_list, start=1):
        if relevant_bin.get(doc_id, 0) >= 1:
            return 1.0 / idx
    return 0.0


def dcg_at_k(relevances: List[float], k: int) -> float:
    """DCG@K genérico (admite relevancia graduada)."""
    k = min(k, len(relevances))
    dcg = 0.0
    for i in range(k):
        rel_i = relevances[i]
        # posición real = i+1 → log2(i+2)
        dcg += rel_i / math.log2(i + 2)
    return dcg


def ndcg_at_k(
    ranked_list: List[str],
    relevance_grades: Dict[str, float],
    k: int
) -> float:
    """
    NDCG@K con relevancia graduada.
    - relevance_grades: diccionario prof_id -> relevancia (0,1,2,...)
    """
    # relevancias según el ranking del sistema
    rels = [float(relevance_grades.get(doc_id, 0.0)) for doc_id in ranked_list]
    dcg = dcg_at_k(rels, k)

    # relevancias ideales (ordenadas de mayor a menor)
    ideal_rels = sorted(relevance_grades.values(), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


# =========================
# Carga de datos
# =========================

def load_eval_data(path: str) -> List[Dict]:
    """
    Carga el archivo JSON con la estructura:
    [
      {
        "call_id": "...",
        "relevance": {...},
        "bm25_ranking": [...],
        "bm25_llm_ranking": [...]
      },
      ...
    ]
    """
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# =========================
# Evaluación por sistema
# =========================

def evaluate_system_on_calls(
    data: List[Dict],
    system_key: str,
    ks: Tuple[int, ...] = (3, 5, 10),
):
    """
    Evalúa un sistema (bm25_ranking o bm25_llm_ranking) sobre todas las convocatorias.

    system_key:
      - "bm25_ranking"
      - "bm25_llm_ranking"

    ks: valores de K para calcular P@K, R@K, NDCG@K
    """
    # acumuladores: {K: [valores_por_convocatoria]}
    precs = {k: [] for k in ks}
    recs = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}
    rrs = []  # MRR no depende de K

    for item in data:
        call_id = item["call_id"]
        ranking = item.get(system_key, [])
        relevance_grades = item.get("relevance", {})

        # diccionario binario para P@K, R@K, MRR
        relevance_bin = {pid: (1 if grade >= 1 else 0)
                         for pid, grade in relevance_grades.items()}

        print(f"\n[Convocatoria {call_id}] Sistema: {system_key}")

        # métricas por cada K
        for k in ks:
            p = precision_at_k(ranking, relevance_bin, k)
            r = recall_at_k(ranking, relevance_bin, k)
            nd = ndcg_at_k(ranking, relevance_grades, k)

            precs[k].append(p)
            recs[k].append(r)
            ndcgs[k].append(nd)

            print(f"  Precision@{k}: {p:.3f} | Recall@{k}: {r:.3f} | NDCG@{k}: {nd:.3f}")

        # RR (no depende de K)
        rr = reciprocal_rank(ranking, relevance_bin)
        rrs.append(rr)
        print(f"  RR: {rr:.3f}")

    # promedios globales
    print("\n=== Métricas promedio para sistema:", system_key, "===")
    for k in ks:
        avg_p = sum(precs[k]) / len(precs[k]) if precs[k] else 0.0
        avg_r = sum(recs[k]) / len(recs[k]) if recs[k] else 0.0
        avg_nd = sum(ndcgs[k]) / len(ndcgs[k]) if ndcgs[k] else 0.0
        print(f"  Precision@{k}: {avg_p:.3f} | Recall@{k}: {avg_r:.3f} | NDCG@{k}: {avg_nd:.3f}")

    mrr = sum(rrs) / len(rrs) if rrs else 0.0
    print(f"  MRR: {mrr:.3f}")

    # devolver por si quieres guardar / graficar
    result = {
        "precision_at_k": {k: sum(precs[k]) / len(precs[k]) for k in ks},
        "recall_at_k": {k: sum(recs[k]) / len(recs[k]) for k in ks},
        "ndcg_at_k": {k: sum(ndcgs[k]) / len(ndcgs[k]) for k in ks},
        "mrr": mrr,
    }
    return result


# =========================
# Entrada principal
# =========================

if __name__ == "__main__":
    # Ruta de tu archivo externo con GT + rankings
    eval_path = "/Users/melaniealvarez/Documents/202510 Noveno Semestre/Proyecto Integrador/PRUEBA 24:11:25/evaluation/eval_data.json"

    data = load_eval_data(eval_path)

    ks = (3, 5, 10)

    print("\n#########################")
    print("# Evaluando BM25 puro   #")
    print("#########################")
    bm25_stats = evaluate_system_on_calls(data, "bm25_ranking", ks=ks)

    print("\n#############################")
    print("# Evaluando BM25 + LLM     #")
    print("#############################")
    bm25_llm_stats = evaluate_system_on_calls(data, "bm25_llm_ranking", ks=ks)

    # Aquí podrías, por ejemplo, guardar los resultados en un JSON:
    out = {
        "bm25": bm25_stats,
        "bm25_llm": bm25_llm_stats,
    }
    out_path = Path("eval_results_summary.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nResumen guardado en: {out_path.resolve()}")
