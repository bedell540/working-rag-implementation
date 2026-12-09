import sys
from pathlib import Path

# Ensure src directory is in sys.path when executed directly
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from bm25 import BM25Search
from loader import load_pscs


def main() -> None:
    data_path = Path(__file__).resolve().parent.parent / "data" / "pscs.json"
    print(f"Loading PSC records from {data_path}...")
    records = load_pscs(data_path)
    print(f"Loaded {len(records)} records. Building BM25 index...")

    keyword_index = BM25Search(records)

    # Use queries from command line arguments if provided, else use defaults
    queries = sys.argv[1:] if len(sys.argv) > 1 else ["1005 brushes", "332999 bayonets", "aircraft turrets"]

    for q in queries:
        print(f"\nQuery: '{q}'")
        results = keyword_index.search(q, top_k=2)
        for hit in results:
            print(" ", hit)


if __name__ == "__main__":
    main()
