# DO NOT CHANGE THE NAME OF THIS FILE
import os
from pathlib import Path
import json
import hashlib
from langchain_core.messages import HumanMessage, messages_to_dict, messages_from_dict
from chatbot import graph
from rag import chunk_documents, index_chunks
from pathlib import Path
from memory import clear_user_memory

# THE FOLLOWING TWO LINES SHOULD NOT BE CHANGED.
# All generated files by your agent should be stored in a folder given by this
# STORAGE_DIR environmental parameter.
# Your agent should use the session ID given by the environment parameter
# SESSION_ID to select conversation memory.
STORAGE_DIR = Path(os.environ.get("AGENT_STORAGE_DIR", "./agent_data")).resolve()
SESSION_ID = os.environ.get("AGENT_SESSION_ID", "default")

session_key = hashlib.sha256(SESSION_ID.encode()).hexdigest()
session_file = STORAGE_DIR / "sessions" / f"{session_key}.json"

if session_file.exists():
    messages = messages_from_dict(
        json.loads(session_file.read_text(encoding="utf-8"))
    )
else:
    messages = []

def answer(prompt: str) -> str:
    global messages

    result = graph.invoke({
        "messages": messages + [HumanMessage(content=prompt)]
    })

    messages = result["messages"]

    session_file.parent.mkdir(parents=True, exist_ok=True)

    session_file.write_text(
        json.dumps(messages_to_dict(messages), ensure_ascii=False),
        encoding="utf-8"
    )

    return messages[-1].content


def reset() -> None:
    global messages
    messages = []

    sessions_dir = STORAGE_DIR / "sessions"

    if sessions_dir.exists():
        for file in sessions_dir.glob("*.json"):
            file.unlink()

    clear_user_memory(STORAGE_DIR)

    return None

def ingest(folder: str) -> int:

    source_folder = Path(folder).expanduser().resolve(strict=True)

    if not source_folder.is_dir():
        raise NotADirectoryError(f"Expected a document folder: {source_folder}")

    paths = sorted(
        path for path in source_folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".txt"
    )

    documents = []

    for path in paths:
        text = path.read_text(encoding="utf-8-sig")

        documents.append({
            "text": text,
            "source": path.relative_to(source_folder).as_posix()
        })

    # Chunking
    chunks = chunk_documents(documents)

    # Indexing and persistence
    index_chunks(chunks, STORAGE_DIR)

    return len(documents)


    
    raise NotImplementedError("Add document processing, chunking, embeddings, and index storage.")
