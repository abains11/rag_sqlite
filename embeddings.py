import requests
from sqlite_vec import serialize_float32

import config


def embed(text):
    response = requests.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": config.EMBEDDING_MODEL, "input": text},
        timeout=120,
    )
    response.raise_for_status()
    return serialize_float32(response.json()["embeddings"][0])