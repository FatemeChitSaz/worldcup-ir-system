"""
Module 4 & 5: Query Processing and Ranking
World Cup Information Retrieval System

Supports:
  - Simple keyword search
  - Boolean queries: AND, OR, NOT
  - Field-restricted queries: team:Argentina, round:Final, referee:Marciniak, player:Messi
  - Phrase queries: "szymon marciniak"
  - Ranked retrieval with TF-IDF (cosine similarity)
"""

import re
import math
from collections import defaultdict
from inverted_index import InvertedIndex
from document_builder import preprocess_text, normalize_name


class QueryParser:
    """
    Parses query strings into an AST-like structure.

    Grammar (simplified):
      query      = clause (AND|OR clause)* (NOT clause)*
      clause     = field_query | phrase_query | term
      field_query= FIELD:VALUE
      phrase_query = "..." 
      term       = word
    """

    FIELD_ALIASES = {
        'team': 'team', 'teams': 'team',
        'round': 'round', 'stage': 'round', 'phase': 'round',
        'referee': 'referee', 'ref': 'referee',
        'venue': 'venue', 'stadium': 'venue',
        'player': 'player', 'scorer': 'player', 'goalscorer': 'player',
    }

    def parse(self, query_str: str) -> dict:
        """
        Returns a parse tree:
          { 'type': 'boolean'|'ranked', 'op': 'AND'|'OR', 'operands': [...] }
          { 'type': 'not', 'operand': ... }
          { 'type': 'field', 'field': str, 'terms': [str] }
          { 'type': 'phrase', 'terms': [str] }
          { 'type': 'term', 'term': str }
        """
        query_str = query_str.strip()

        upper = query_str.upper()
        has_boolean = bool(re.search(r'\bAND\b|\bOR\b|\bNOT\b', query_str))

        if has_boolean:
            return self._parse_boolean(query_str)
        else:
            return self._parse_ranked(query_str)

    def _parse_boolean(self, query_str: str) -> dict:
        """Parse boolean query."""
        tokens = self._tokenize_boolean(query_str)
        return self._build_boolean_tree(tokens)

    def _tokenize_boolean(self, query_str: str) -> list:
        tokens = []
        parts = re.split(r'\b(AND|OR|NOT)\b', query_str, flags=re.IGNORECASE)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part.upper() in ('AND', 'OR', 'NOT'):
                tokens.append({'type': 'op', 'op': part.upper()})
            else:
                clause = self._parse_clause(part)
                if clause:
                    tokens.append(clause)
        return tokens

    def _build_boolean_tree(self, tokens: list) -> dict:
        """Build a simple left-to-right boolean tree."""
        if not tokens:
            return {'type': 'term', 'term': ''}
        result = None
        i = 0
        pending_op = 'AND'
        not_next = False

        while i < len(tokens):
            token = tokens[i]
            if token.get('type') == 'op':
                op = token['op']
                if op == 'NOT':
                    not_next = True
                else:
                    pending_op = op
                i += 1
                continue

            node = token
            if not_next:
                node = {'type': 'not', 'operand': node}
                not_next = False

            if result is None:
                result = node
            else:
                result = {'type': 'boolean', 'op': pending_op, 'left': result, 'right': node}
            i += 1

        return result or {'type': 'term', 'term': ''}

    def _parse_ranked(self, query_str: str) -> dict:
        """Parse a ranked (non-boolean) query into a list of clauses."""
        clauses = []
        tokens = re.findall(r'"[^"]*"|\S+', query_str)
        for token in tokens:
            clause = self._parse_clause(token)
            if clause:
                clauses.append(clause)

        if len(clauses) == 1:
            return clauses[0]
        return {'type': 'ranked', 'clauses': clauses}

    def _parse_clause(self, token: str) -> dict | None:
        token = token.strip()
        if not token:
            return None

        if token.startswith('"') and token.endswith('"'):
            phrase = token[1:-1]
            terms = preprocess_text(phrase, remove_stops=False)
            return {'type': 'phrase', 'terms': terms}

        field_match = re.match(r'^(\w+):(.+)$', token)
        if field_match:
            field_raw = field_match.group(1).lower()
            value = field_match.group(2).strip('"')
            field = self.FIELD_ALIASES.get(field_raw, field_raw)
            terms = preprocess_text(normalize_name(value))
            return {'type': 'field', 'field': field, 'terms': terms}

        terms = preprocess_text(normalize_name(token))
        if not terms:
            return None
        if len(terms) == 1:
            return {'type': 'term', 'term': terms[0]}
        return {'type': 'phrase', 'terms': terms}


class QueryExecutor:
    """Executes parsed query trees against an InvertedIndex."""

    def __init__(self, index: InvertedIndex):
        self.index = index

    def execute(self, node: dict) -> set[int]:
        """Return set of matching doc_ids for a boolean/structural query."""
        ntype = node.get('type')

        if ntype == 'term':
            term = node['term']
            return self.index.get_doc_ids(term)

        elif ntype == 'phrase':
            return self._phrase_search(node['terms'])

        elif ntype == 'field':
            return self._field_search(node['field'], node['terms'])

        elif ntype == 'not':
            all_docs = set(self.index.doc_info.keys())
            return all_docs - self.execute(node['operand'])

        elif ntype == 'boolean':
            left = self.execute(node['left'])
            right = self.execute(node['right'])
            op = node['op']
            if op == 'AND':
                return left & right
            elif op == 'OR':
                return left | right
            return left

        elif ntype == 'ranked':
            result = set()
            for clause in node.get('clauses', []):
                result |= self.execute(clause)
            return result

        return set()

    def _phrase_search(self, terms: list[str]) -> set[int]:
        """Find documents containing all terms in consecutive positions."""
        if not terms:
            return set()
        if len(terms) == 1:
            return self.index.get_doc_ids(terms[0])

        candidate_docs = self.index.get_doc_ids(terms[0])
        for term in terms[1:]:
            candidate_docs &= self.index.get_doc_ids(term)

        if not candidate_docs:
            return set()

        result = set()
        for doc_id in candidate_docs:
            positions_0 = self.index.get_postings(terms[0]).get(doc_id, [])
            found = False
            for start_pos in positions_0:
                match = True
                for offset, term in enumerate(terms[1:], 1):
                    postings = self.index.get_postings(term).get(doc_id, [])
                    if (start_pos + offset) not in postings:
                        match = False
                        break
                if match:
                    found = True
                    break
            if found:
                result.add(doc_id)
        return result

    def _field_search(self, field: str, terms: list[str]) -> set[int]:
        if not terms:
            return set()
        result = None
        for term in terms:
            docs = self.index.get_field_doc_ids(field, term)
            result = docs if result is None else result & docs
        return result or set()


class Ranker:
    """
    Ranks documents using TF-IDF with cosine similarity.
    Query vector vs document vector.
    """

    def __init__(self, index: InvertedIndex):
        self.index = index

    def rank(self, query_terms: list[str], candidate_docs: set[int] | None = None,
             top_k: int = 10) -> list[tuple[int, float]]:
        """
        Score documents by cosine similarity to query.
        If candidate_docs is None, search all documents.
        Returns sorted list of (doc_id, score).
        """
        if not query_terms:
            return []

        if candidate_docs is None:
            candidate_docs = set()
            for term in query_terms:
                candidate_docs |= self.index.get_doc_ids(term)

        if not candidate_docs:
            return []

        query_tf: dict[str, float] = defaultdict(float)
        for term in query_terms:
            query_tf[term] += 1
        query_vec: dict[str, float] = {}
        for term, freq in query_tf.items():
            idf = self.index.idf(term)
            query_vec[term] = (1 + math.log(freq)) * idf if freq > 0 else 0.0

        q_mag = math.sqrt(sum(v**2 for v in query_vec.values()))
        if q_mag == 0:
            return []

        scores: dict[int, float] = defaultdict(float)

        for term, q_weight in query_vec.items():
            if q_weight == 0:
                continue
            postings = self.index.get_postings(term)
            for doc_id, positions in postings.items():
                if doc_id not in candidate_docs:
                    continue
                d_weight = self.index.tf_idf(term, doc_id)
                scores[doc_id] += q_weight * d_weight

        for doc_id in scores:
            doc_len = self.index.doc_info.get(doc_id, {}).get('length', 1)
            d_mag = math.sqrt(doc_len) if doc_len > 0 else 1
            scores[doc_id] /= (q_mag * d_mag)

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return ranked[:top_k]



class SearchEngine:
    """
    Main search interface combining parser, executor, and ranker.
    """

    def __init__(self, index: InvertedIndex):
        self.index = index
        self.parser = QueryParser()
        self.executor = QueryExecutor(index)
        self.ranker = Ranker(index)

    def search(self, query_str: str, top_k: int = 10) -> list[dict]:
        """
        Execute a search and return ranked results.
        Handles both boolean and ranked queries.
        """
        query_str = query_str.strip()
        if not query_str:
            return []

        parse_tree = self.parser.parse(query_str)
        query_terms = preprocess_text(normalize_name(
            re.sub(r'\b(AND|OR|NOT)\b', ' ', query_str, flags=re.IGNORECASE)
        ))

        upper = query_str.upper()
        has_boolean = bool(re.search(r'\bAND\b|\bOR\b|\bNOT\b', query_str))
        has_field = bool(re.search(r'\w+:\S+', query_str))

        if has_boolean or has_field:
            candidate_docs = self.executor.execute(parse_tree)
            if not candidate_docs:
                return []
            ranked = self.ranker.rank(query_terms, candidate_docs, top_k=top_k)
        else:
            ranked = self.ranker.rank(query_terms, candidate_docs=None, top_k=top_k)

        results = []
        for rank, (doc_id, score) in enumerate(ranked, 1):
            info = self.index.doc_info.get(doc_id, {})
            results.append({
                'rank': rank,
                'doc_id': doc_id,
                'score': round(score, 4),
                'home_team': info.get('home_team', ''),
                'away_team': info.get('away_team', ''),
                'stage': info.get('stage', ''),
                'score_str': info.get('score', ''),
                'year': info.get('year', ''),
                'venue': info.get('venue', ''),
                'referee': info.get('referee', ''),
            })

        return results

    def format_results(self, results: list[dict], query: str) -> str:
        if not results:
            return f"No results found for: '{query}'"
        lines = [f"\nSearch results for: '{query}'", "=" * 60]
        for r in results:
            lines.append(
                f"Rank {r['rank']:2d} | DocID: {r['doc_id']:4d} | "
                f"{r['home_team']} vs {r['away_team']} | "
                f"{r['stage']} {r['year']} | "
                f"Score: {r['score_str']} | "
                f"TF-IDF: {r['score']:.4f}"
            )
        return '\n'.join(lines)


if __name__ == '__main__':
    from document_builder import load_and_build_documents
    from inverted_index import InvertedIndex

    docs = load_and_build_documents('/mnt/user-data/uploads/matches_1930_2022.csv')
    idx = InvertedIndex()
    idx.build(docs)

    engine = SearchEngine(idx)

    test_queries = [
        "messi final",
        "mbappe AND goal",
        "penalty AND quarter-finals",
        "own goal",
        "extra time goal",
        "yellow cards argentina",
        "team:Argentina round:Final",
        'referee:"Szymon Marciniak"',
        "captain luka modric",
        "0-0 draw",
    ]

    for q in test_queries:
        results = engine.search(q, top_k=3)
        print(engine.format_results(results, q))
        print()
