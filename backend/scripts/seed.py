import os
import re
from pathlib import Path

from app.config import get_settings
from app.db import insert_documents
from app.embeddings import build_embedder
from app.schema import migrate_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"


def chunk_markdown(text: str) -> list[str]:
    parts = re.split(r"(?m)^(#{1,3} .*)$", text)
    sections: list[str] = []
    if parts[0].strip():
        sections.append(parts[0].strip())
    for index in range(1, len(parts), 2):
        heading = parts[index].strip()
        body = parts[index + 1].strip() if index + 1 < len(parts) else ""
        if body:
            sections.append(f"{heading}\n{body}".strip())
    return [section for section in sections if section]


def load_documents(data_dir: Path) -> list[dict]:
    documents_dir = data_dir / "documents"
    if not documents_dir.is_dir():
        return []
    documents: list[dict] = []
    for path in sorted(documents_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        if content:
            documents.append({"content": content, "metadata": {"source": path.name}})
    return documents


def main() -> None:
    settings = get_settings()
    data_dir = Path(os.environ.get("DATA_DIR", str(DEFAULT_DATA_DIR)))
    documents = load_documents(data_dir)
    if not documents:
        raise SystemExit(
            f"No markdown files found in {data_dir / 'documents'}. "
            "Copy data.example to data and add your own content."
        )
    embedder = build_embedder(settings)
    rows: list[dict] = []
    for document in documents:
        source = document["metadata"]["source"]
        for chunk_index, chunk in enumerate(chunk_markdown(document["content"])):
            rows.append(
                {
                    "content": chunk,
                    "embedding": embedder.embed(chunk),
                    "metadata": {"source": source, "chunk": chunk_index},
                }
            )
    dim = len(rows[0]["embedding"])
    migrate_schema(
        settings.database_url,
        embedding_dim=dim,
        default_tenant_id=settings.default_tenant_id,
        default_tenant_slug=settings.default_tenant_slug,
        default_tenant_name=settings.default_tenant_name,
        recreate_documents=True,
    )
    insert_documents(settings.database_url, settings.default_tenant_id, rows)
    print(f"Seeded {len(rows)} documents from {data_dir} (embedding_dim={dim})")


if __name__ == "__main__":
    main()
