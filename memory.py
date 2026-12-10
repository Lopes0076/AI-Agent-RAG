import json
from pathlib import Path
from threading import Lock

memory_lock = Lock()

DEFAULT_STORAGE_DIR = Path("./agent_data")

def get_memory_file(storage_dir: Path) -> Path:
    """Garante que a pasta de armazenamento existe e devolve o caminho do ficheiro JSON."""
    storage_dir.mkdir(parents=True, exist_ok=True)
    return storage_dir / "user_memory.json"

def load_user_memory(storage_dir: Path) -> dict:
    """Carrega os dados da memoria permanente a partir do ficheiro JSON."""
    memory_file = get_memory_file(storage_dir)
    if memory_file.exists():
        try:
            with open(memory_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_user_fact(storage_dir: Path, key: str, value: str) -> None:
    """Guarda ou atualiza um facto na memória permanente."""

    with memory_lock:
        data = load_user_memory(storage_dir)
        data[key] = value

        memory_file = get_memory_file(storage_dir)

        with open(memory_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        

def clear_user_memory(storage_dir: Path) -> None:
    """Apaga o ficheiro de memória permanente ."""
    memory_file = get_memory_file(storage_dir)
    if memory_file.exists():
        memory_file.unlink()
