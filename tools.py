import os
import re
import math
from datetime import datetime


def calculator(expression: str) -> str:
    """Evaluate a math expression safely."""
    try:
        # Only allow safe math characters
        cleaned = expression.strip()
        if not re.match(r'^[0-9+\-*/().%\s]+$', cleaned):
            return f"Error: unsafe expression '{cleaned}'"
        result = eval(cleaned)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


def get_current_time(timezone: str = "UTC") -> str:
    """Return the current date and time."""
    now = datetime.now()
    return f"Current date and time: {now.strftime('%Y-%m-%d %H:%M:%S')}"


def text_summarizer(text: str) -> str:
    """Summarize text by extracting key sentences."""
    sentences = text.split('.')
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if len(sentences) <= 3:
        return text
    # Take first, middle, and last sentence as summary
    summary = [sentences[0], sentences[len(sentences)//2], sentences[-1]]
    return '. '.join(summary) + '.'


def word_counter(text: str) -> str:
    """Count words, sentences, and characters in text."""
    words = len(text.split())
    sentences = text.count('.') + text.count('!') + text.count('?')
    characters = len(text)
    return f"Words: {words}, Sentences: {sentences}, Characters: {characters}"

def web_search(query: str) -> str:
    """Search the web using DuckDuckGo and return top results."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        output = []
        for r in results:
            output.append(f"Title: {r['title']}\nSnippet: {r['body']}\nURL: {r['href']}")
        return "\n\n".join(output)
    except Exception as e:
        return f"Search error: {str(e)}"