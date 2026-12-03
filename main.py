"""
main.py — World Cup IR System Entry Point
==========================================
Usage:
  python main.py                     # run demo queries + evaluation
  python main.py "messi final"       # search single query
  python main.py --interactive       # interactive REPL
"""

import sys
import os

# Make sure we can import from same directory
sys.path.insert(0, os.path.dirname(__file__))

from document_builder import load_and_build_documents
from inverted_index import InvertedIndex
from query_engine import SearchEngine
from evaluation import evaluate

CSV_PATH = 'matches_1930_2022.csv'
INDEX_PATH = '/home/claude/ir_project/index.json'


def build_system(csv_path: str = CSV_PATH) -> SearchEngine:
    """Load data, build index, return search engine."""
    print("\n[1/3] Loading and building documents...")
    docs = load_and_build_documents(csv_path)

    print("\n[2/3] Building inverted index...")
    idx = InvertedIndex()
    idx.build(docs)
    idx.stats()

    print("\n[3/3] Search engine ready.\n")
    engine = SearchEngine(idx)
    return engine


def demo(engine: SearchEngine):
    """Run a set of demo queries."""
    demo_queries = [
        "messi",
        "mbappe goal",
        "messi final",
        "mbappe AND goal",
        "penalty AND quarter-finals",
        "own goal",
        "extra time goal",
        "yellow cards argentina",
        "substitutions france",
        "matches in lusail",
        "referee marciniak",
        "captain luka modric",
        "penalty miss",
        "red card",
        "0-0 draw",
        "team:Portugal player:Goncalo Ramos",
        "round:Semi-finals team:Morocco",
        'referee:"Szymon Marciniak"',
    ]

    print("=" * 70)
    print("DEMO QUERIES")
    print("=" * 70)

    for q in demo_queries:
        results = engine.search(q, top_k=5)
        print(engine.format_results(results, q))
        print()


def interactive(engine: SearchEngine):
    """Simple interactive search REPL."""
    print("\nWorld Cup IR System — Interactive Mode")
    print("Type a query and press Enter. Type 'quit' to exit.\n")
    print("Examples:")
    print("  messi final")
    print("  mbappe AND goal")
    print("  team:Argentina round:Final")
    print('  referee:"Szymon Marciniak"')
    print("  NOT brazil")
    print()

    while True:
        try:
            query = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() in ('quit', 'exit', 'q'):
            print("Bye!")
            break

        top_k = 10
        if query.startswith('k='):
            parts = query.split(None, 1)
            try:
                top_k = int(parts[0][2:])
                query = parts[1] if len(parts) > 1 else ''
            except Exception:
                pass

        results = engine.search(query, top_k=top_k)
        print(engine.format_results(results, query))
        print()


def main():
    args = sys.argv[1:]

    if '--help' in args or '-h' in args:
        print(__doc__)
        return

    engine = build_system()

    if '--interactive' in args or '-i' in args:
        interactive(engine)
        return

    if '--eval' in args or '-e' in args:
        evaluate(engine, top_k=10)
        return

    if args and not args[0].startswith('--'):
        query = ' '.join(args)
        results = engine.search(query, top_k=10)
        print(engine.format_results(results, query))
        return

    demo(engine)
    print("\n" + "=" * 70)
    print("Running evaluation...")
    evaluate(engine, top_k=10)


if __name__ == '__main__':
    main()
