import json
import os

from Logic.preprocess import Preprocessor
from Logic.indexer.index import Index
from Logic.indexer.document_lengths_index import DocumentLengthsIndex
from Logic.indexer.metadata_index import Metadata_index
from Logic.indexer.tiered_index import Tiered_index


DATA_PATH = "crawled.json"
INDEX_PATH = "index/"


def tokenize(text: str) -> list:
    """
    Convert preprocessed string to list of tokens
    """
    if not text:
        return []
    return text.split()


def main():
    os.makedirs(INDEX_PATH, exist_ok=True)

    # 1️⃣ Load raw documents
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw_docs = json.load(f)

    preprocessor = Preprocessor()
    processed_docs = []

    # 2️⃣ Preprocess + tokenize
    for book in raw_docs:
        processed_docs.append({
            "id": str(book["id"]),

            "characters": tokenize(
                preprocessor.preprocess_text(" ".join(book.get("characters", [])))
            ),

            "genres": tokenize(
                preprocessor.preprocess_text(" ".join(book.get("genres", [])))
            ),

            "description": tokenize(
                preprocessor.preprocess_text(book.get("description", ""))
            )
        })

    # 3️⃣ Build inverted indexes
    indexer = Index(processed_docs)
    indexer.store_index(INDEX_PATH, "documents")
    indexer.store_index(INDEX_PATH, "characters")
    indexer.store_index(INDEX_PATH, "genres")
    indexer.store_index(INDEX_PATH, "description")

    # 4️⃣ Build auxiliary indexes
    DocumentLengthsIndex(INDEX_PATH)
    Metadata_index(INDEX_PATH)
    Tiered_index(INDEX_PATH)

    print("✅ All indexes built successfully.")


if __name__ == "__main__":
    main()
