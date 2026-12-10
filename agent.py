# DO NOT CHANGE THE NAME OF THIS FILE
import os
from pathlib import Path
from langchain_core.messages import HumanMessage
from chatbot import graph
from rag import load_documents, chunk_documents, index_chunks
from pathlib import Path
from rag import search_documents
from memory import clear_user_memory

# THE FOLLOWING TWO LINES SHOULD NOT BE CHANGED.
# All generated files by your agent should be stored in a folder given by this
# STORAGE_DIR environmental parameter.
# Your agent should use the session ID given by the environment parameter
# SESSION_ID to select conversation memory.
STORAGE_DIR = Path(os.environ.get("AGENT_STORAGE_DIR", "./agent_data")).resolve()
SESSION_ID = os.environ.get("AGENT_SESSION_ID", "default")

messages = []

def answer(prompt: str) -> str:
    global messages

    messages.append(HumanMessage(content=prompt))

    result = graph.invoke({"messages": messages})

    messages = result["messages"]

    return messages[-1].content


def reset() -> None:
    """Clear all the conversation history memory; return None.

    A call to this function should only delete the conversation history.
    The document index (RAG) should be maintained.
    """

    global messages

    messages = []#esvaziar historico de mensagens

    clear_user_memory(STORAGE_DIR)#apagar a memoria do utilizador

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
