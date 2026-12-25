import time

from llm import call_ollama
from search import hybrid_search


def format_context(chunks):
    return "\n---\n".join(
        f"SOURCE {i}:\nFrom r/{c['subreddit']} by u/{c['author']} (Score: {c['votes']})\n"
        f"Title: {c['title']}\nContent:\n{c['content']}"
        for i, c in enumerate(chunks, 1)
    )


def build_prompt(question, chunks):
    return f"""You are a helpful assistant. Answer using ONLY the retrieved information below.
1. If the answer is not in it, say you do not know.
2. Do not use outside knowledge.
3. Cite the source for every claim, like [Source 1].

RETRIEVED INFORMATION:
{format_context(chunks)}

USER QUESTION: {question}

ANSWER:"""


def answer_question(conn, question, num_chunks=5):
    start = time.time()
    chunks = hybrid_search(conn, question, limit=num_chunks)
    if not chunks:
        return "No relevant information found in the database."
    print(f"Retrieved {len(chunks)} chunks in {time.time() - start:.2f}s")

    start = time.time()
    answer = call_ollama(build_prompt(question, chunks))
    print(f"Generated answer in {time.time() - start:.2f}s")
    return answer