"""
Build the Chroma vector store from india_tourism_dataset.json.

Run once (locally or as part of the Render build):
    python ingest.py            # builds only if the collection is empty
    python ingest.py --rebuild  # wipes and rebuilds
"""
import json
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "india_tourism_dataset.json")


def _fmt(value):
    if isinstance(value, dict):
        return "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(_fmt(v) for v in value)
    return str(value)


def load_documents():
    with open(DATASET_PATH, encoding="utf-8") as f:
        records = json.load(f)

    docs = []
    for rec in records:
        name = rec.get("destination_name") or rec.get("state") or f"Destination {rec.get('id')}"
        lines = [f"Destination: {name}"]
        for key, value in rec.items():
            if key in ("destination_name", "coordinates", "data_sources", "last_updated"):
                continue
            lines.append(f"{key.replace('_', ' ').title()}: {_fmt(value)}")

        coords = rec.get("coordinates") or {}
        metadata = {
            "destination_id": rec.get("id"),
            "destination_name": name,
            "state": rec.get("state") or "",
            "region": rec.get("region") or "",
        }
        if coords.get("latitude") is not None and coords.get("longitude") is not None:
            metadata["latitude"] = float(coords["latitude"])
            metadata["longitude"] = float(coords["longitude"])

        docs.append(Document(page_content="\n".join(lines), metadata=metadata))
    return docs


def ensure_index(vectorstore, rebuild=False):
    """Populate the vector store if it is empty (or always, with rebuild=True)."""
    count = vectorstore._collection.count()
    if count and not rebuild:
        print(f"Vector store already has {count} documents; skipping ingestion.")
        return count

    if rebuild and count:
        vectorstore.reset_collection()

    docs = load_documents()
    ids = [str(d.metadata["destination_id"]) for d in docs]
    vectorstore.add_documents(docs, ids=ids)
    count = vectorstore._collection.count()
    print(f"Ingested {count} destination documents into the vector store.")
    return count


if __name__ == "__main__":
    from RAG_Pipeline import vectorstore
    ensure_index(vectorstore, rebuild="--rebuild" in sys.argv)
