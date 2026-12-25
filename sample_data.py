from database import setup_database
from ingest import store_post

FIELDS = ("post_id", "title", "content", "subreddit", "author", "score")

ROWS = [
    ("post001", "ELI5: What is machine learning?",
    ("Machine learning is teaching a computer to recognize patterns by showing it many "
     "examples instead of programming exact rules. It is used in spam filters, "
     "recommendation systems and voice assistants."),
     "explainlikeimfive", "curious_user", 245),
    ("post002", "Best Python libraries for beginners?",
    ("Start with NumPy for numerical computing, Pandas for data manipulation, Matplotlib "
     "for plotting, Requests for HTTP and Flask for simple web apps. Pick one based on "
     "your project."),
     "learnpython", "python_mentor", 189),
    ("post003", "How do vector databases work?",
        ("Vector databases store data as high-dimensional vectors that represent meaning. A "
     "query is converted to a vector and the database finds the most similar ones using "
        "cosine similarity. This enables search by meaning rather than exact keywords."),
     "programming", "db_expert", 156),
]


def load_sample_data(conn):
    for row in ROWS:
        store_post(conn, dict(zip(FIELDS, row)))
    print(f"Loaded {len(ROWS)} sample posts")


if __name__ == "__main__":
    load_sample_data(setup_database())