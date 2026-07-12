"""Helpers for safely reading Anthropic Messages API responses.

Newer Claude models (e.g. claude-sonnet-5) can return a `thinking` content block
BEFORE the `text` block. Code that assumes ``response.content[0].text`` then reads
the thinking block, whose ``.text`` is ``None``, and crashes downstream with
``argument of type 'NoneType' is not iterable``. Always select the text block by
type instead of by position.
"""

from typing import Any


def get_response_text(response: Any) -> str:
    """Return the concatenated text of all text blocks in a Messages response.

    Skips non-text blocks (e.g. ``thinking``). Returns an empty string if the
    response has no text blocks.
    """
    if response is None or not getattr(response, "content", None):
        return ""

    texts = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", None)
            if text:
                texts.append(text)

    return "".join(texts)
