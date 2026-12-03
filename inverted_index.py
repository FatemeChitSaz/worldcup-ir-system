"""
Module 3: Inverted Index Builder
World Cup Information Retrieval System
"""

import json
import math
from collections import defaultdict
from document_builder import preprocess_text


class InvertedIndex:
    """
    Inverted index storing:
      term → { doc_id: [positions] }
    Also stores term frequency (TF) and document frequency (DF).
    Supports field-level indexing.
    """

    def __init__(self):
        self.index: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))

        self.field_index: dict[str, dict[str, dict[int, list[int]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )

        self.doc_info: dict[int, dict] = {}

        self.num_docs: int = 0

    def build(self, documents: list):
        """Build the index from a list of document dicts."""
        self.num_docs = len(documents)
        print(f"[InvertedIndex] Building index for {self.num_docs} documents...")

        for doc in documents:
            doc_id = doc['doc_id']

            tokens = preprocess_text(doc['raw_text'])
            self._index_tokens(tokens, doc_id, field=None)

            self._index_field(doc.get('home_team', '') + ' ' + doc.get('away_team', ''),
                              doc_id, 'team')
            self._index_field(doc.get('stage', ''), doc_id, 'round')
            self._index_field(doc.get('referee', ''), doc_id, 'referee')
            self._index_field(doc.get('venue', ''), doc_id, 'venue')
            self._index_field(' '.join(doc.get('home_scorers', []) + doc.get('away_scorers', [])),
                              doc_id, 'player')
            self._index_field(doc.get('home_team', '') + ' ' + doc.get('away_team', ''),
                              doc_id, 'team')

            self.doc_info[doc_id] = {
                'length': len(tokens),
                'home_team': doc['home_team'],
                'away_team': doc['away_team'],
                'stage': doc['stage'],
                'score': doc['score'],
                'year': doc['year'],
                'date': doc['date'],
                'venue': doc['venue'],
                'referee': doc['referee'],
                'has_extra_time': doc['has_extra_time'],
                'has_penalties': doc['has_penalties'],
                'has_own_goal': doc['has_own_goal'],
            }

        self.index = {t: dict(postings) for t, postings in self.index.items()}
        self.field_index = {
            f: {t: dict(postings) for t, postings in terms.items()}
            for f, terms in self.field_index.items()
        }

        total_terms = len(self.index)
        print(f"[InvertedIndex] Done. Unique terms: {total_terms}")

    def _index_tokens(self, tokens: list[str], doc_id: int, field: str | None):
        for pos, token in enumerate(tokens):
            self.index[token][doc_id].append(pos)
            if field:
                self.field_index[field][token][doc_id].append(pos)

    def _index_field(self, text: str, doc_id: int, field: str):
        tokens = preprocess_text(text)
        for pos, token in enumerate(tokens):
            self.field_index[field][token][doc_id].append(pos)

    def get_postings(self, term: str) -> dict[int, list[int]]:
        """Return postings list for a term: {doc_id: [positions]}"""
        return self.index.get(term, {})

    def get_doc_ids(self, term: str) -> set[int]:
        return set(self.get_postings(term).keys())

    def get_field_doc_ids(self, field: str, term: str) -> set[int]:
        return set(self.field_index.get(field, {}).get(term, {}).keys())

    def document_frequency(self, term: str) -> int:
        return len(self.get_postings(term))

    def term_frequency(self, term: str, doc_id: int) -> int:
        return len(self.get_postings(term).get(doc_id, []))

    def tf(self, term: str, doc_id: int) -> float:
        freq = self.term_frequency(term, doc_id)
        return 1 + math.log(freq) if freq > 0 else 0.0

    def idf(self, term: str) -> float:
        df = self.document_frequency(term)
        if df == 0:
            return 0.0
        return math.log(self.num_docs / df)

    def tf_idf(self, term: str, doc_id: int) -> float:
        return self.tf(term, doc_id) * self.idf(term)

    def stats(self):
        print(f"  Total documents : {self.num_docs}")
        print(f"  Unique terms    : {len(self.index)}")
        print(f"  Field indexes   : {list(self.field_index.keys())}")

    def top_terms(self, n: int = 20) -> list[tuple[str, int]]:
        """Return top-n most frequent terms by document frequency."""
        return sorted(
            [(t, len(p)) for t, p in self.index.items()],
            key=lambda x: -x[1]
        )[:n]

    def save(self, path: str):
        data = {
            'num_docs': self.num_docs,
            'index': {t: {str(k): v for k, v in p.items()} for t, p in self.index.items()},
            'field_index': {
                f: {t: {str(k): v for k, v in p.items()} for t, p in terms.items()}
                for f, terms in self.field_index.items()
            },
            'doc_info': {str(k): v for k, v in self.doc_info.items()},
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"[InvertedIndex] Saved to {path}")

    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.num_docs = data['num_docs']
        self.index = {t: {int(k): v for k, v in p.items()} for t, p in data['index'].items()}
        self.field_index = {
            f: {t: {int(k): v for k, v in p.items()} for t, p in terms.items()}
            for f, terms in data['field_index'].items()
        }
        self.doc_info = {int(k): v for k, v in data['doc_info'].items()}
        print(f"[InvertedIndex] Loaded from {path}. Docs: {self.num_docs}, Terms: {len(self.index)}")


if __name__ == '__main__':
    from document_builder import load_and_build_documents
    docs = load_and_build_documents('/mnt/user-data/uploads/matches_1930_2022.csv')
    idx = InvertedIndex()
    idx.build(docs)
    idx.stats()
    print("\nTop 20 terms:")
    for t, df in idx.top_terms(20):
        print(f"  {t:25s} df={df}")
    print("\nPostings for 'messi':", idx.get_doc_ids('messi'))
    idx.save('/home/claude/ir_project/index.json')
