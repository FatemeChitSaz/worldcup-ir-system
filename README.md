# FIFA World Cup Search Engine (Information Retrieval System)

🌐 **English** | [فارسی](README.fa.md)

A from-scratch information retrieval system that searches **964 FIFA World Cup matches (1930–2022)**. Every match is one document; queries are answered with an **inverted positional index** and ranked with **TF-IDF + cosine similarity**. Built as the final project of an Information Retrieval course (University of Isfahan, Computer Engineering, Spring 2026).

## Features

- **Document builder** – parses semi-structured CSV columns (goals, cards, substitutions, penalties, notes such as *extra time* / *own goal*) into a searchable text document per match.
- **Preprocessing** – lower-casing, accent normalization (e.g. *Ángel Di María → angel di maria*), HTML-entity cleanup, stop-word removal. Stemming is deliberately **not** used, to keep proper names intact.
- **Positional inverted index** – `term → {doc_id: [positions]}`, plus per-field indexes for `team`, `round`, `referee`, `venue`, `player`.
- **Query types**
  | Type | Example |
  |---|---|
  | Keyword (ranked) | `messi final` |
  | Boolean | `mbappe AND goal`, `penalty AND quarter-finals`, `NOT brazil` |
  | Field query | `team:Argentina round:Final`, `venue:Lusail` |
  | Phrase query | `referee:"Szymon Marciniak"` |
- **Ranking** – log-scaled TF × IDF with cosine similarity; Boolean/field queries first select candidates, then rank them.
- **Evaluation** – Precision@K, Recall@K, F1, Average Precision, MAP and NDCG@K over 10 hand-judged queries.

## Project structure

```
src/
├── main.py              # entry point: demo, single query, interactive mode, evaluation
├── document_builder.py  # CSV parsing, document building, preprocessing
├── inverted_index.py    # positional + field inverted index, TF/IDF
├── query_engine.py      # query parser, executor, TF-IDF ranker, SearchEngine
└── evaluation.py        # relevance judgments and IR metrics
docs/
└── project-report-fa.pdf  # full project report (Persian)
```

## Getting started

```bash
pip install -r requirements.txt
```

The dataset is **not** included. Place `matches_1930_2022.csv` inside `src/` (the file name is set by `CSV_PATH` in `main.py`), then:

```bash
cd src
python main.py                       # demo queries + evaluation
python main.py "messi final"         # single query
python main.py --interactive         # interactive search shell
python main.py --eval                # evaluation only
```

Interactive tips: prefix a query with `k=20` to change the number of results, and type `quit` to exit.

## Example

```
Query> messi final
Rank 1 | DocID: 0 | Argentina vs France | Final 2022 | Score: 3-3 | TF-IDF: 0.9841
```

## Results

| Metric | Value |
|---|---|
| Documents (matches) | 964 |
| Unique terms | 6,691 |
| Field indexes | 5 |
| MAP (10 queries) | 0.556 |

Known weaknesses (analysed in the report): generic queries made of very frequent words (e.g. `extra time goal`, `yellow cards argentina`) score poorly under plain TF-IDF; Precision@10 is naturally low for single-answer queries; old matches (1930s–1950s) have less complete event data; no stemming. A suggested improvement is using structured boolean filters (e.g. *has extra time*, *has penalties*) before ranking.

## Tech stack

Python 3.10+ · pandas

## Documentation

The detailed methodology and evaluation are in [`docs/project-report-fa.pdf`](docs/project-report-fa.pdf) (Persian).

## License

MIT
