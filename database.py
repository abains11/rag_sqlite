import sqlite3

import sqlite_vec

import config

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS posts (
    post_id    TEXT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    title      TEXT,
    content    TEXT,
    subreddit  TEXT,
    author     TEXT,
    score      INTEGER
);
CREATE TABLE IF NOT EXISTS content_chunks (
    chunk_id    INTEGER PRIMARY KEY,
    post_id     TEXT REFERENCES posts(post_id),
    chunk_index INTEGER,
    content     TEXT,
    UNIQUE (post_id, chunk_index)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vec USING vec0(
    chunk_id  INTEGER PRIMARY KEY,
    embedding float[{config.EMBEDDING_DIM}] distance_metric=cosine
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, content='content_chunks', content_rowid='chunk_id'
);
"""


def setup_database(db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(SCHEMA)
    return conn