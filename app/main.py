import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown

from .rag import init_vector_store, retrieve
from .tooling import get_summary_by_title

load_dotenv()
console = Console()

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()

MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """Ești Smart Librarian, un asistent care recomandă o singură carte, pe baza contextului RAG.
Reguli:
- Analizează contextul primit (lista de fragmente/titluri).
- Alege o (1) recomandare clară și justifică scurt de ce se potrivește.
- După recomandare, **apelează tool-ul get_summary_by_title** cu titlul exact pentru a obține rezumatul complet.
- NU inventa titluri. Alege doar din contextul RAG.
- Limbaj: concis, prietenos.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_summary_by_title",
            "description": "Returnează rezumatul complet pentru un titlu exact de carte",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Titlul exact al cărții"}
                },
                "required": ["title"]
            }
        }
    }
]

def build_context(snippets: List[Dict]) -> str:
    lines = []
    for i, s in enumerate(snippets, start=1):
        lines.append(f"[{i}] Title: {s['title']}\n{s['document']}")
    return "\n\n".join(lines)

def chat_once(question: str):
    coll = init_vector_store(persist_dir=os.path.join(os.path.dirname(__file__), "..", "chroma"))
    hits = retrieve(coll, question, top_k=3)
    context = build_context(hits) if hits else "No context."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "system", "content": f"Context RAG:\n{context}"}
    ]

    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.2,
    )

    msg = resp.choices[0].message

    if msg.tool_calls:
        # Expect exactly one tool call with the chosen title
        for call in msg.tool_calls:
            if call.function.name == "get_summary_by_title":
                import json
                args = json.loads(call.function.arguments or "{}")
                title = args.get("title", "").strip()
                full_summary = get_summary_by_title(title)
                # Display assistant's recommendation, then the tool result
                console.print(Markdown(msg.content or ""))
                console.print(Markdown(f"### Rezumat complet pentru **{title}**\n{full_summary}"))
                return

    # Fallback: just print model output
    console.print(Markdown(msg.content or "Nu am putut genera un răspuns."))

def main():
    console.print("[bold green]Smart Librarian (CLI) – RAG + Tool[/bold green]")
    console.print("Tastează întrebarea ta despre cărți. Scrie 'exit' pentru a ieși.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nLa revedere!")
            break
        if q.lower() in {"exit", "quit"}:
            console.print("La revedere!")
            break
        if not q:
            continue
        chat_once(q)

if __name__ == "__main__":
    main()
