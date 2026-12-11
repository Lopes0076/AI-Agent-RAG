from dotenv import load_dotenv

import os
from langchain_ollama import OllamaEmbeddings
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

load_dotenv()

embeddings = OllamaEmbeddings(
    model=os.environ["OLLAMA_EMBEDDING_MODEL"],
    base_url=os.environ["OLLAMA_BASE_URL"],
    num_ctx=2048,
    client_kwargs={
        "headers": {
            "Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"
        }
    }
)

def load_documents(folder: str) -> list:
    source_folder = Path(folder).resolve(strict=True)

    if not source_folder.is_dir():
        raise NotADirectoryError(source_folder)

    documents = []

    for path in sorted(source_folder.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".txt":
            documents.append({
                "text": path.read_text(encoding="utf-8-sig"),
                "source": path.relative_to(source_folder).as_posix()
            })

    return documents

def chunk_documents(documents: list) -> list:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for document in documents:

        texts = splitter.split_text(document["text"])

        for index, text in enumerate(texts):

            chunks.append({
                "text": text,
                "source": document["source"],
                "chunk_id": index
            })

    return chunks

def embed_chunks(chunks: list) -> list:

    texts = [chunk["text"] for chunk in chunks]

    if not texts:
        return []

    vectors = embeddings.embed_documents(texts)

    return vectors

def index_chunks(chunks: list, storage_dir: Path) -> int:

    vectors = embed_chunks(chunks)

    client = chromadb.PersistentClient(
        path=str(storage_dir / "chroma")
    )

    # Substituir a indexação anterior
    client.get_or_create_collection("knowledge_base")
    client.delete_collection("knowledge_base")

    collection = client.create_collection(
        name="knowledge_base",
        embedding_function=None,
        metadata={"hnsw:space": "cosine"}
    )

    if chunks:
        collection.add(
            ids=[
                f"{chunk['source']}:{chunk['chunk_id']}"
                for chunk in chunks
            ],
            documents=[
                chunk["text"] for chunk in chunks
            ],
            embeddings=vectors,
            metadatas=[
                {
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"]
                }
                for chunk in chunks
            ]
        )

    return collection.count()

def search_documents(
    query: str,
    storage_dir: Path,
    k: int = 3
) -> list:

    client = chromadb.PersistentClient(
        path=str(storage_dir / "chroma")
    )

    collection = client.get_or_create_collection(
        name="knowledge_base",
        embedding_function=None,
        metadata={"hnsw:space": "cosine"}
    )

    if collection.count() == 0:
        return []

    query_vector = embeddings.embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for i in range(len(results["documents"][0])):

        retrieved.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "chunk_id": results["metadatas"][0][i]["chunk_id"],
            "distance": results["distances"][0][i]
        })

    return retrieved
