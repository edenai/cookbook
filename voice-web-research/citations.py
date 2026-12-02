"""Source cards for the numbered plain-text URLs requested by the voice demo."""


def cited_sources(references: str, retrieved: dict[str, str]) -> list[dict[str, str]]:
    cards = []
    seen = set()
    for token in references.split():
        url = token[1:-1] if token.startswith("<") and token.endswith(">") else token
        if url in retrieved and url not in seen and url.startswith(("https://", "http://")):
            cards.append({"title": retrieved[url], "url": url})
            seen.add(url)
    return cards
