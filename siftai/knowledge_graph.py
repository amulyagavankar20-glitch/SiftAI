import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List

DEFAULT_DATABASE_PATH = Path(__file__).parent.parent / "data" / "knowledge_graph.db"


def _connect(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=30)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def initialize_knowledge_graph(database_path: Path = DEFAULT_DATABASE_PATH) -> None:
    with _connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT NOT NULL UNIQUE,
                snippet TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS relationships (
                topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                relation TEXT NOT NULL,
                PRIMARY KEY (topic_id, paper_id, relation)
            );
            """
        )


def save_research_graph(
    question: str,
    sources: Iterable[Dict[str, str]],
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> List[str]:
    initialize_knowledge_graph(database_path)
    paper_ids: List[str] = []
    with _connect(database_path) as connection:
        topic = connection.execute(
            "INSERT INTO topics(question) VALUES (?) "
            "ON CONFLICT(question) DO UPDATE SET question=excluded.question "
            "RETURNING id",
            (question,),
        ).fetchone()
        if topic is None:
            raise RuntimeError("Unable to create knowledge-graph topic.")
        topic_id = topic[0]
        for source in sources:
            paper_id = source["id"]
            connection.execute(
                "INSERT INTO papers(id, title, url, snippet) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, "
                "url=excluded.url, snippet=excluded.snippet",
                (paper_id, source.get("title", ""), source["url"], source.get("snippet", "")),
            )
            connection.execute(
                "INSERT OR IGNORE INTO relationships(topic_id, paper_id, relation) "
                "VALUES (?, ?, ?)",
                (topic_id, paper_id, "supports"),
            )
            paper_ids.append(paper_id)
    return paper_ids


def get_topic_relationships(
    question: str,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> List[Dict[str, str]]:
    initialize_knowledge_graph(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT papers.id, papers.title, papers.url, relationships.relation "
            "FROM topics JOIN relationships ON relationships.topic_id = topics.id "
            "JOIN papers ON papers.id = relationships.paper_id "
            "WHERE topics.question = ? ORDER BY papers.id",
            (question,),
        ).fetchall()
    return [
        {"id": row[0], "title": row[1], "url": row[2], "relation": row[3]}
        for row in rows
    ]
