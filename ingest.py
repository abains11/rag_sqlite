from chunking import chunk_text
from embeddings import embed


def delete_chunks(conn, post_id):
    """Remove a post's chunks from all three places, so re-loading is safe."""
    rows = conn.execute(
        "SELECT chunk_id, content FROM content_chunks WHERE post_id = ?", (post_id,)
    ).fetchall()
    for row in rows:
        conn.execute("DELETE FROM chunk_vec WHERE chunk_id = ?", (row["chunk_id"],))
        conn.execute(
            "INSERT INTO chunks_fts (chunks_fts, rowid, content) VALUES ('delete', ?, ?)",
            (row["chunk_id"], row["content"]),
        )
    conn.execute("DELETE FROM content_chunks WHERE post_id = ?", (post_id,))


def store_post(conn, post):
    with conn:  # one transaction: all or nothing
        delete_chunks(conn, post["post_id"])
        conn.execute(
            "INSERT OR REPLACE INTO posts (post_id, title, content, subreddit, author, score) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (post["post_id"], post["title"], post["content"], post["subreddit"],
             post["author"], post.get("score", 0)),
        )
        chunks = chunk_text(f"{post['title']}\n\n{post['content']}")
        for index, text in enumerate(chunks):
            chunk_id = conn.execute(
                "INSERT INTO content_chunks (post_id, chunk_index, content) VALUES (?, ?, ?)",
                (post["post_id"], index, text),
            ).lastrowid
            conn.execute(
                "INSERT INTO chunk_vec (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, embed(text)),
            )
            conn.execute(
                "INSERT INTO chunks_fts (rowid, content) VALUES (?, ?)", (chunk_id, text)
            )
    return len(chunks)