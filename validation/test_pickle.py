import pickle
from pprint import pprint

with open("data/index_bm25.pkl", "rb") as f:
    data = pickle.load(f)

bm25 = data["bm25"]

print("\n=== RAW DOCUMENTS OF FIRST PROFESSOR ===")
pprint(data["corpus_docs"][0][0])

print("\n=== EXAMPLE 10 TOKENS USED BY BM25 FOR DOC 0 (FROM DOC_FREQS) ===")
tokens = list(bm25.doc_freqs[0].keys())
print(tokens[:10])

tokens_prof1 = bm25.doc_freqs[0].keys()

print("\n=== IDF VALUES ONLY FOR PROF 1 ===")
for i, tok in enumerate(tokens_prof1):
    print(tok, "→", bm25.idf.get(tok))
    if i > 10:
        break

print("\n=== DOCUMENT LENGTHS ===")
print(bm25.doc_len)

print("\n=== AVERAGE DOCUMENT LENGTH ===")
print(bm25.avgdl)

