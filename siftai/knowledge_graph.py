import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional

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
                snippet TEXT NOT NULL DEFAULT '',
                quality_score REAL DEFAULT 0.0
            );
            CREATE TABLE IF NOT EXISTS topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                UNIQUE(name, entity_type)
            );
            CREATE TABLE IF NOT EXISTS relationships (
                topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                relation TEXT NOT NULL,
                entity_id INTEGER REFERENCES entities(id) ON DELETE SET NULL,
                detail TEXT DEFAULT '',
                PRIMARY KEY (topic_id, paper_id, relation, detail)
            );
            """
        )


def _upsert_entity(connection: sqlite3.Connection, name: str, entity_type: str) -> Optional[int]:
    name = (name or "").strip()
    if not name or name.lower() in {"n/a", "not reported", "unknown", ""}:
        return None
    connection.execute(
        "INSERT INTO entities(name, entity_type) VALUES (?, ?) "
        "ON CONFLICT(name, entity_type) DO NOTHING",
        (name, entity_type),
    )
    row = connection.execute(
        "SELECT id FROM entities WHERE name = ? AND entity_type = ?",
        (name, entity_type),
    ).fetchone()
    return row[0] if row else None


def save_research_graph(
    question: str,
    sources: Iterable[Dict[str, str]],
    claims: Optional[Iterable[Dict]] = None,
    contradictions: Optional[Iterable[Dict]] = None,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> List[str]:
    initialize_knowledge_graph(database_path)
    paper_ids: List[str] = []
    claims = list(claims or [])
    contradictions = list(contradictions or [])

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
                "INSERT INTO papers(id, title, url, snippet, quality_score) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, "
                "url=excluded.url, snippet=excluded.snippet, quality_score=excluded.quality_score",
                (
                    paper_id,
                    source.get("title", ""),
                    source["url"],
                    source.get("snippet", ""),
                    float(source.get("quality_score") or 0.0),
                ),
            )
            connection.execute(
                "INSERT OR IGNORE INTO relationships(topic_id, paper_id, relation, detail) "
                "VALUES (?, ?, ?, ?)",
                (topic_id, paper_id, "supports", source.get("title", "")[:200]),
            )
            paper_ids.append(paper_id)

        for claim in claims:
            paper_id = claim.get("source_id")
            if not paper_id:
                continue
            method_id = _upsert_entity(connection, claim.get("methodology") or "", "method")
            dataset_id = _upsert_entity(
                connection, claim.get("sample_size_or_dataset") or "", "dataset"
            )
            if method_id:
                connection.execute(
                    "INSERT OR IGNORE INTO relationships(topic_id, paper_id, relation, entity_id, detail) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (topic_id, paper_id, "uses_method", method_id, claim.get("claim", "")[:180]),
                )
            if dataset_id:
                connection.execute(
                    "INSERT OR IGNORE INTO relationships(topic_id, paper_id, relation, entity_id, detail) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (topic_id, paper_id, "uses_dataset", dataset_id, claim.get("claim", "")[:180]),
                )
            connection.execute(
                "INSERT OR IGNORE INTO relationships(topic_id, paper_id, relation, detail) "
                "VALUES (?, ?, ?, ?)",
                (topic_id, paper_id, "reports_finding", claim.get("claim", "")[:220]),
            )

        for item in contradictions:
            connection.execute(
                "INSERT OR IGNORE INTO relationships(topic_id, paper_id, relation, detail) "
                "VALUES (?, ?, ?, ?)",
                (
                    topic_id,
                    item.get("source_a") or "unknown",
                    "contradicts",
                    f"{item.get('claim_a', '')[:100]} || {item.get('claim_b', '')[:100]}",
                ),
            )

    return paper_ids


def get_topic_relationships(
    question: str,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> List[Dict[str, str]]:
    initialize_knowledge_graph(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT papers.id, papers.title, papers.url, relationships.relation, "
            "COALESCE(entities.name, ''), relationships.detail "
            "FROM topics JOIN relationships ON relationships.topic_id = topics.id "
            "JOIN papers ON papers.id = relationships.paper_id "
            "LEFT JOIN entities ON entities.id = relationships.entity_id "
            "WHERE topics.question = ? ORDER BY relationships.relation, papers.id",
            (question,),
        ).fetchall()
    return [
        {
            "id": row[0],
            "title": row[1],
            "url": row[2],
            "relation": row[3],
            "entity": row[4],
            "detail": row[5],
        }
        for row in rows
    ]
