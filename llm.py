import requests

import config


def test_ollama():
    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException:
        print("Ollama is not running. Open the Ollama app or run: ollama serve")
        return False
    print("Ollama models:", [m["name"] for m in response.json().get("models", [])])
    return True


def call_ollama(prompt):
    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "top_p": 0.9, "num_ctx": 4096},
    }
    try:
        response = requests.post(f"{config.OLLAMA_URL}/api/generate", json=payload, timeout=600)
        response.raise_for_status()
        return response.json()["response"]
    except requests.RequestException as e:
        return f"Error calling Ollama: {e}"