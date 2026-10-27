from pathlib import Path

from siftai.knowledge_graph import get_topic_relationships, save_research_graph


def test_knowledge_graph_persists_topic_relationships(tmp_path: Path):
    database_path = tmp_path / "knowledge.db"
    sources = [
        {
            "id": "src-1",
            "title": "A paper",
            "url": "https://example.com/paper",
            "snippet": "Evidence",
        }
    ]

    assert save_research_graph("agent systems", sources, database_path) == ["src-1"]
    assert get_topic_relationships("agent systems", database_path) == [
        {
            "id": "src-1",
            "title": "A paper",
            "url": "https://example.com/paper",
            "relation": "supports",
        }
    ]
