"""Local tool ranking with a conservative full-catalogue fallback."""
import math
import re

from app.llm import content_tokens


def cosine(a, b):
    norms = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


def rank(query, tools, embedder=None):
    terms = content_tokens(query)
    similarities = {}
    if embedder and tools:
        descriptions = [f"{t.name.replace('_', ' ')} {t.category}: {t.description}" for t in tools]
        vector, *examples = embedder.embed([query, *descriptions]).vectors
        similarities = {tool.name: max(0.0, cosine(vector, example))
                        for tool, example in zip(tools, examples)}
    ranked = []
    for tool in tools:
        names = content_tokens(tool.name.replace("_", " ") + " " + tool.category)
        description = content_tokens(tool.description)
        score = (2 * len(terms & names) + len(terms & description)) / (3 * max(1, len(terms)))
        ranked.append((score + 0.25 * similarities.get(tool.name, 0.0), tool.name, tool))
    return sorted(ranked, key=lambda row: (-row[0], row[1]))


def route(query, tools, top_k, confidence, embedder=None):
    ranked = rank(query, tools, embedder)
    if not ranked or ranked[0][0] < confidence:
        return list(tools)
    cutoff = ranked[min(top_k, len(ranked)) - 1][0]
    selected = {name for index, (score, name, _) in enumerate(ranked)
                if index < top_k or (score > 0 and score == cutoff)}
    parts = re.split(r"\b(?:and then|then|also)\b", query, flags=re.IGNORECASE)
    if len(parts) > 1:
        for part in parts[:5]:
            best_score, name, _ = rank(part, tools)[0]
            if best_score >= confidence and best_score > 0:
                selected.add(name)
    return [tool for _, name, tool in ranked if name in selected]

