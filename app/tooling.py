import json
from pathlib import Path

_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "books_full.json"

def load_books_full():
    with open(_DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

_BOOKS = None

def get_summary_by_title(title: str) -> str:
    """
    Caută titlul și returnează rezumatul complet.
    Dacă titlul nu există, întoarce un mesaj politicos.
    """
    global _BOOKS
    if _BOOKS is None:
        _BOOKS = load_books_full()
    return _BOOKS.get(title, "Îmi pare rău, nu am un rezumat complet pentru acest titlu.")
