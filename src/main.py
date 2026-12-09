import sys
from pathlib import Path

# Ensure src directory is in sys.path when executed directly
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from bm25 import BM25Search
from config import get_default_model, get_embedding_provider
from hybrid import HybridSearch
from loader import load_pscs
from vector_search import VectorSearch


def main() -> None:
    data_path = Path(__file__).resolve().parent.parent / "data" / "pscs.json"
    print(f"Loading PSC records from {data_path}...")
    records = load_pscs(data_path)
    print(f"Loaded {len(records)} records.")

    provider = get_embedding_provider()
    model = get_default_model(provider)
    print(f"Embedding backend: provider='{provider}', model='{model}'")

    print("\nBuilding BM25 keyword index...")
    keyword_index = BM25Search(records)

    # Use first 50 records for quick interactive CLI demo to avoid long initial embedding wait
    sample_size = 50
    print(f"Building VectorSearch index on sample of {sample_size} records...")
    vector_index = VectorSearch(records[:sample_size], provider=provider, model=model)

    print(f"Building HybridSearch index on sample of {sample_size} records...")
    hybrid_index = HybridSearch(records[:sample_size], embed_model=model, provider=provider)

    queries = sys.argv[1:] if len(sys.argv) > 1 else ["1005 brushes", "aircraft turrets"]

    for q in queries:
        print(f"\n{'='*60}\nQuery: '{q}'")
        print("\n--- BM25 Keyword Search ---")
        bm25_results = keyword_index.search(q, top_k=2)
        for hit in bm25_results:
            print(" ", hit)

        print(f"\n--- Vector Semantic Search ({provider}: {model}) ---")
        vector_results = vector_index.search(q, top_k=2)
        for hit in vector_results:
            print(" ", hit)

        print("\n--- Hybrid Search (Reciprocal Rank Fusion) ---")
        hybrid_results = hybrid_index.search(q, top_k=2)
        for hit in hybrid_results:
            print(" ", hit)


if __name__ == "__main__":
    main()
