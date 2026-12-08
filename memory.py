import json
from pathlib import Path
from langchain_core.tools import tool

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
    """Guarda ou atualiza um facto sobre o utilizador na memória permanente."""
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
        
        
@tool
def store_user_info(key: str, value: str) -> str:
    """Guarda ou atualiza uma informação ou preferência pessoal do utilizador na memória permanente.
    Exemplos de key: 'nome', 'curso', 'preferencia_linguagem', 'hobbies'."""
    save_user_fact(DEFAULT_STORAGE_DIR, key, value)
    return f"Informação guardada com sucesso: {key} = {value}"