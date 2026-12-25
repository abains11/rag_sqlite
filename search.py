import re

import config
from embeddings import embed


def semantic_results(conn, query, k):
    rows = conn.execute(
        "SELECT chunk_id, distance FROM chunk_vec "
        "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (embed(query), k),
    )
    return {r["chunk_id"]: 1 - r["distance"] for r in rows}


def keyword_results(conn, query, k):
    # Quote each word so "?" or "-" in a question cannot break FTS5 syntax
    words = re.findall(r"\w+", query)
    if not words:
        return {}
    match = " OR ".join(f'"{w}"' for w in words)
    rows = conn.execute(
        "SELECT rowid, bm25(chunks_fts) AS rank FROM chunks_fts "
        "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
        (match, k),
    ).fetchall()
    scores = {r["rowid"]: -r["rank"] for r in rows}  # higher is better
    best = max(scores.values(), default=0)
    return {i: s / best for i, s in scores.items()} if best > 0 else {}


def hybrid_search(conn, query, limit=5, semantic_weight=config.SEMANTIC_WEIGHT):
    semantic = semantic_results(conn, query, limit * 2)
    keyword = keyword_results(conn, query, limit * 2)
    scores = {
        i: semantic_weight * semantic.get(i, 0) + (1 - semantic_weight) * keyword.get(i, 0)
        for i in semantic.keys() | keyword.keys()
    }
    results = []
    for chunk_id in sorted(scores, key=scores.get, reverse=True)[:limit]:
        row = conn.execute(
            "SELECT c.content, p.title, p.subreddit, p.author, p.score AS votes "
            "FROM content_chunks c JOIN posts p USING (post_id) WHERE c.chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        results.append({**dict(row), "score": scores[chunk_id]})
    return results