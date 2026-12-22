"""Tkinter desktop front end."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .engine import SearchEngine, SearchResult
from .snippets import highlight_spans

FONT = "Segoe UI"
PAGE = "#f2f4f8"


class SearchApp:
    """A search bar above a scrollable, highlighted list of results."""

    def __init__(self, engine: SearchEngine, top_k: int) -> None:
        self.engine = engine
        self.top_k = top_k
        self.root = tk.Tk()
        self.root.title("SciFact search")
        self.root.geometry("950x650")
        self.root.configure(bg=PAGE)
        self._build_search_bar()
        self._build_results_box()

    def _build_search_bar(self) -> None:
        bar = tk.Frame(self.root, bg="#ffffff", padx=16, pady=14)
        bar.pack(fill=tk.X)
        self.entry = tk.Entry(bar, font=(FONT, 14), relief=tk.FLAT, bg="#f0f2f5")
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 10))
        self.entry.bind("<Return>", lambda _event: self.run_search())
        self.entry.focus()
        tk.Button(
            bar, text="Search", font=(FONT, 12, "bold"), bg="#2563eb", fg="white",
            relief=tk.FLAT, padx=20, pady=6, command=self.run_search,
        ).pack(side=tk.RIGHT)

    def _build_results_box(self) -> None:
        frame = tk.Frame(self.root, bg=PAGE, padx=20, pady=10)
        frame.pack(fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.box = tk.Text(
            frame, wrap=tk.WORD, font=(FONT, 11), bg=PAGE, relief=tk.FLAT,
            cursor="arrow", state=tk.DISABLED, yscrollcommand=scrollbar.set,
        )
        self.box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.box.yview)

        self.box.tag_configure(
            "title", font=(FONT, 13, "bold"), foreground="#1e3a8a", spacing1=10, spacing3=4
        )
        self.box.tag_configure("meta", font=(FONT, 9), foreground="#6b7280")
        self.box.tag_configure("snippet", foreground="#111827", spacing3=12)
        self.box.tag_configure("highlight", background="#fde68a")

    def run_search(self) -> None:
        query = self.entry.get().strip()
        if not query:
            return
        terms = self.engine.tokenizer.tokenize(query)
        results = self.engine.search(query, self.top_k)

        self.box.config(state=tk.NORMAL)
        self.box.delete("1.0", tk.END)
        if not results:
            self.box.insert(tk.END, "No results found.")
        for result in results:
            self._insert_result(result, terms)
        self.box.config(state=tk.DISABLED)

    def _insert_result(self, result: SearchResult, terms: list[str]) -> None:
        self.box.insert(tk.END, f"{result.rank}. ", "title")
        self._insert_highlighted(result.title, terms, "title")
        self.box.insert(tk.END, f"\nDocument {result.doc_id}, score {result.score:.3f}\n", "meta")
        self._insert_highlighted(result.snippet, terms, "snippet")
        self.box.insert(tk.END, "\n\n")

    def _insert_highlighted(self, text: str, terms: list[str], tag: str) -> None:
        position = 0
        for start, end in highlight_spans(text, terms, self.engine.tokenizer):
            self.box.insert(tk.END, text[position:start], tag)
            self.box.insert(tk.END, text[start:end], (tag, "highlight"))
            position = end
        self.box.insert(tk.END, text[position:], tag)

    def run(self) -> None:
        self.root.mainloop()
