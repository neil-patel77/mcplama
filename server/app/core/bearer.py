"""Authorization value for a shared or per-user bearer token.

One helper for every upstream path (Test connection and /connect), so a saved token
that passes Test also works on /connect. A saved value may be bare or may already carry
a leading "Bearer " in any case, padded with whitespace. Either way the upstream gets
exactly one prefix.
"""
import re

_LEADING_BEARER = re.compile(r"^bearer\s+", re.IGNORECASE)


def bearer_header_value(raw: str | None) -> str:
    """Return the Authorization value for a bearer token.

    Strips surrounding whitespace, drops ONE leading case-insensitive "Bearer " if present,
    then prefixes "Bearer ". An empty or missing value gives "Bearer " (the same output
    /connect has always produced for an empty shared value).
    """
    value = (raw or "").strip()
    value = _LEADING_BEARER.sub("", value, count=1).strip()
    return f"Bearer {value}"
