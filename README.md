# Smart Librarian – RAG + Tool (No optionals)

Proiect minimal care recomandă cărți pe baza intereselor utilizatorului folosind **OpenAI GPT + RAG (ChromaDB)** și apoi completează răspunsul cu un **rezumat detaliat** returnat printr-un **tool** `get_summary_by_title` înregistrat în OpenAI Chat API (function calling).


## Cerințe acoperite
- Bază de date cu 10+ cărți: `data/book_summaries.md` (pentru RAG) și `data/books_full.json` (rezumate complete pentru tool).
- Vector store: **ChromaDB** cu **OpenAI embeddings** `text-embedding-3-small`
- Retriever semantic (căutare după temă/context)
- Chatbot CLI care:
  - primește o întrebare (ex: „Vreau o carte despre prietenie și magie”)
  - face RAG peste Chroma
  - cere modelului o recomandare
  - modelul apelează tool-ul `get_summary_by_title`
  - aplicația execută tool-ul și afișează **rezumatul complet** după recomandare

## Structură
```
smart-librarian/
  app/
    main.py            # CLI cu RAG + OpenAI + tool calling
    rag.py             # inițializare și interogare Chroma
    tooling.py         # get_summary_by_title + încărcare JSON
  data/
    book_summaries.md  # 12+ titluri cu rezumate scurte (index RAG)
    books_full.json    # rezumate complete folosite de tool
  chroma/              # directorul de persistență Chroma (se creează la runtime)
  requirements.txt
  README.md
  .env.example
```

## Setup

1) **Creează și activează un venv (recomandat)**
```bash
python -m venv .venv

.venv\Scripts\activate
```

2) **Instalare dependențe**
```bash
pip install -r requirements.txt
```

3) **Config chei**
Copiază `.env.example` în `.env` și completează:
```
OPENAI_API_KEY=sk-................
```

4) **Încărcare inițială a datelor în Chroma (se face automat la primul run)**
Primul run al CLI va popula Chroma din `data/book_summaries.md` (dacă indexul nu există).

5) **Rulare CLI**
```bash
python -m app.main
```
Exemple de întrebări:
- `Vreau o carte despre libertate și control social.`
- `Ce-mi recomanzi dacă iubesc poveștile fantastice?`
- `Ce este 1984?`

Tastează `exit` pentru a ieși.


