from database import setup_database
from llm import test_ollama
from rag import answer_question
from sample_data import load_sample_data


def main():
    conn = setup_database()
    if not test_ollama():
        return
    if conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 0:
        load_sample_data(conn)

    print("Ask a question (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if question:
            print(f"\nAnswer: {answer_question(conn, question)}")
    conn.close()


if __name__ == "__main__":
    main()