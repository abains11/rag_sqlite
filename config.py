DB_PATH = "reddit_rag.db"
EMBEDDING_MODEL = "all-minilm"
EMBEDDING_DIM = 384
CHUNK_SIZE = 150      # words; this model ignores text past 256 tokens
CHUNK_OVERLAP = 40
SEMANTIC_WEIGHT = 0.7
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:3b"   # low RAM? try "llama3.2:3b"b