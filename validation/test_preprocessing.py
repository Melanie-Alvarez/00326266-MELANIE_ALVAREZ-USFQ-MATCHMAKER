# src/validate_preprocessing.py
import pickle
import numpy as np
from collections import Counter
from text_preprocessing import preprocess_text


def main(index_path="data/index_bm25.pkl"):
    print("\n=== VALIDATING PREPROCESSING QUALITY ===")

    # ------------------------
    # 1. Load index
    # ------------------------
    with open(index_path, "rb") as f:
        data = pickle.load(f)

    bm25 = data["bm25"]
    profiles = data["profiles"]
    corpus_docs = data["corpus_docs"]  # raw documents
    languages = data.get("languages", None)

    # ------------------------
    # 2. Compute vocab sizes
    # ------------------------
    print("\n[1] Vocabulary Size Analysis")

    # raw vocabulary
    raw_vocab = Counter()
    for docs in corpus_docs:
        for d in docs:
            for w in d.lower().split():
                raw_vocab[w] += 1

    # clean vocabulary (BM25 token space)
    clean_vocab = Counter()
    for freqs in bm25.doc_freqs:
        clean_vocab.update(freqs)

    print(f"- Raw vocabulary size: {len(raw_vocab)}")
    print(f"- Clean vocabulary size: {len(clean_vocab)}")
    reduction = 1 - len(clean_vocab) / len(raw_vocab)
    print(f"- Vocabulary reduction: {reduction:.2%}")

    # ------------------------
    # 3. Tokens per professor
    # ------------------------
    print("\n[2] Tokens per professor")

    token_counts = [len(freq) for freq in bm25.doc_freqs]

    print(f"- Mean tokens/doc: {np.mean(token_counts):.2f}")
    print(f"- Min tokens/doc: {np.min(token_counts)}")
    print(f"- Max tokens/doc: {np.max(token_counts)}")

    # quality signals
    too_low = sum(1 for x in token_counts if x < 10)
    too_high = sum(1 for x in token_counts if x > 2000)

    print(f"- Docs with <10 tokens: {too_low}")
    print(f"- Docs with >2000 tokens: {too_high}")

    # ------------------------
    # 4. Stopword elimination rate
    # ------------------------
    print("\n[3] Stopword Removal Efficiency")

    total_raw_tokens = sum(len(d.split()) for docs in corpus_docs for d in docs)
    total_clean_tokens = sum(sum(freqs.values()) for freqs in bm25.doc_freqs)

    eliminated = total_raw_tokens - total_clean_tokens
    print(f"- Raw tokens: {total_raw_tokens}")
    print(f"- Clean tokens: {total_clean_tokens}")
    print(f"- Eliminated tokens: {eliminated}")
    print(f"- Stopword elimination rate: {eliminated / total_raw_tokens:.2%}")

    # ------------------------
    # 5. Query-to-corpus coherence test
    # ------------------------
    print("\n[4] Query-to-Corpus Coherence Test")

    sample_query = """
    machine learning medical imaging convolutional model deep neural network
    """
    query_tokens = preprocess_text(sample_query)

    # Check if these tokens appear frequently in professors
    matches = 0
    for q in query_tokens:
        for freqs in bm25.doc_freqs:
            if q in freqs:
                matches += 1
                break

    coherence = matches / len(query_tokens)
    print(f"- Query tokens: {query_tokens}")
    print(f"- Coherence score: {coherence:.2%}")

    # ------------------------
    # 6. Score aggregation
    # ------------------------
    print("\n[5] Preprocessing Quality Score")

    score = 1.0

    # Vocabulary too large or too small penalizes score
    if reduction < 0.10:
        score -= 0.25  # not enough cleaning
    if reduction > 0.80:
        score -= 0.25  # too aggressive

    # Token count problems
    if too_low > 0:
        score -= 0.10
    if too_high > 0:
        score -= 0.10

    # Coherence between query and corpus
    if coherence < 0.50:
        score -= 0.25
    elif coherence < 0.70:
        score -= 0.10

    final_score = max(0.0, min(1.0, score))
    print(f"\nPREPROCESSING QUALITY SCORE = {final_score:.2f} / 1.00")

    if final_score >= 0.85:
        print("(GOOD ✔)")
    elif final_score >= 0.60:
        print("(OKAY ~)")
    else:
        print("(POOR ✘) – revise preprocessing")

    print("\n=== VALIDATION COMPLETE ===")


if __name__ == "__main__":
    main()
