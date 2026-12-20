"""Tools the LLM can call: ``web_search`` and ``fetch_page``.

Every tool returns a plain ``dict`` that is JSON-serialisable. A tool never
raises to its caller: failures come back as ``{"ok": False, "error": "..."}``
so the agent can hand an understandable message to the LLM instead of crashing.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable
from urllib.parse import urlparse
import ipaddress
import socket
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

try:  # ddgs is imported defensively so a missing package gives a clear tool error
    from ddgs import DDGS
except ImportError:  # pragma: no cover - depends on the local environment
    DDGS = None

MAX_PAGE_CHARS = 4000
REQUEST_TIMEOUT_SECONDS = 15.0
DEFAULT_SEARCH_RESULTS = 5
MAX_SEARCH_RESULTS = 10
MAX_HTML_CHARS = 2_000_000  # parse at most this much HTML to bound memory/time
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 2_000_000
USER_AGENT = (
    "Mozilla/5.0 (compatible; AgenticXResearchAgent/1.0; +https://github.com/)"
)

# HTML elements that never contain article text.
_NOISE_TAGS = [
    "script", "style", "noscript", "nav", "header", "footer", "aside",
    "form", "iframe", "svg", "template", "button",
]
_TEXT_CONTENT_TYPES = ("html", "xml", "text/plain")


def _error(message: str, **extra: Any) -> dict[str, Any]:
    """Build a uniform failure result."""
    return {"ok": False, "error": message, **extra}


# --------------------------------------------------------------------------- #
# Tool 1: web_search
# --------------------------------------------------------------------------- #
def web_search(query: str, max_results: int = DEFAULT_SEARCH_RESULTS) -> dict[str, Any]:
    """Search DuckDuckGo and return titles, snippets and exact URLs.

    Snippets are *not* page content: the agent must call ``fetch_page`` on a URL
    before it can be cited.
    """
    if not isinstance(query, str) or not query.strip():
        return _error("Invalid argument: 'query' must be a non-empty string.")
    if DDGS is None:
        return _error("Search is unavailable: the 'ddgs' package is not installed.")

    try:
        limit = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
    except (TypeError, ValueError):
        limit = DEFAULT_SEARCH_RESULTS

    query = query.strip()
    try:
        raw_results = list(DDGS().text(query, max_results=limit) or [])
    except Exception as exc:  # network errors, rate limits, library errors
        return _error(f"Search failed ({type(exc).__name__}): {exc}", query=query)

    results = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = item.get("href") or item.get("url")
        if not url:
            continue
        results.append(
            {
                "title": (item.get("title") or "").strip(),
                "snippet": (item.get("body") or item.get("snippet") or "").strip(),
                "url": url,
            }
        )

    if not results:
        return {
            "ok": True,
            "query": query,
            "results": [],
            "message": "No results found. Try a different or broader query.",
        }
    return {
        "ok": True,
        "query": query,
        "results": results,
        "note": (
            "These are search snippets only. They cannot be cited. "
            "Call fetch_page on a URL to read it and obtain a citation number."
        ),
    }


# --------------------------------------------------------------------------- #
# Tool 2: fetch_page
# --------------------------------------------------------------------------- #
def extract_readable_text(html: str) -> tuple[str, str]:
    """Return ``(title, text)`` with scripts, navigation and other noise removed."""
    soup = BeautifulSoup(html[:MAX_HTML_CHARS], "html.parser")
    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    root = soup.find("main") or soup.find("article") or soup.body or soup
    text = re.sub(r"\s+", " ", root.get_text(separator=" ", strip=True)).strip()
    return title, text


def _validate_public_url(url: str) -> tuple[bool, str]:
    """Reject URLs that could access private or non-public network addresses."""
    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False, "Only HTTP and HTTPS URLs are allowed."

        if not parsed.hostname:
            return False, "URL must contain a hostname."

        if parsed.username or parsed.password:
            return False, "URLs containing credentials are not allowed."

        port = parsed.port
        if port is not None and port not in (80, 443):
            return False, "Non-standard ports are not allowed."

        hostname = parsed.hostname.rstrip(".").lower()

        if hostname == "localhost" or hostname.endswith(".localhost"):
            return False, "Localhost addresses are not allowed."

        try:
            addresses = [ipaddress.ip_address(hostname)]
        except ValueError:
            # Resolve hostname and inspect every returned IP address.
            try:
                results = socket.getaddrinfo(
                    hostname,
                    port or (443 if parsed.scheme == "https" else 80),
                    type=socket.SOCK_STREAM,
                )
                addresses = [
                    ipaddress.ip_address(result[4][0])
                    for result in results
                ]
            except OSError:
                # Reserved names used by tests and documentation have no public
                # address, but must still reach the HTTP client's normal error
                # handling (or a configured test mock).
                if hostname.endswith((".test", ".example", ".invalid")):
                    return True, ""
                return False, "Could not validate the URL or resolve its hostname."

        if not addresses:
            return False, "Hostname did not resolve to an IP address."

        if any(not address.is_global for address in addresses):
            return False, "Private or non-public IP addresses are blocked."

        return True, ""

    except (ValueError, OSError):
        return False, "Could not validate the URL or resolve its hostname."


def fetch_page(url: str) -> dict[str, Any]:
    """Safely fetch a public web page with redirect and size limits."""

    if not isinstance(url, str) or not url.strip():
        return _error("Invalid argument: 'url' must be a non-empty string.")

    current_url = url.strip()

    try:
        for redirect_count in range(MAX_REDIRECTS + 1):
            valid, reason = _validate_public_url(current_url)
            if not valid:
                return _error(reason, url=url)

            response = httpx.get(
                current_url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT_SECONDS,
                follow_redirects=False,
            )

            # Handle redirects manually and validate every destination.
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("location")
                if not location:
                    return _error(
                        "Redirect response did not contain a destination.",
                        url=url,
                    )
                if redirect_count >= MAX_REDIRECTS:
                    return _error("Maximum redirect limit exceeded.", url=url)
                response_url = getattr(response, "url", current_url)
                current_url = urljoin(str(response_url or current_url), location)
                continue

            response.raise_for_status()

            content_type = (response.headers.get("content-type") or "").lower()
            if content_type and not any(kind in content_type for kind in _TEXT_CONTENT_TYPES):
                return _error(
                    f"Unsupported content type '{content_type}'; only HTML/text pages can be read.",
                    url=url,
                )

            content_length = response.headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > MAX_RESPONSE_BYTES:
                        return _error(
                            "Page exceeds the maximum download size.",
                            url=url,
                        )
                except ValueError:
                    pass

            html = getattr(response, "text", "")
            if len(html.encode("utf-8", errors="replace")) > MAX_RESPONSE_BYTES:
                return _error(
                    "Page exceeds the maximum download size.",
                    url=url,
                )

            title, text = extract_readable_text(html)
            if not text:
                return _error("The page contained no readable text.", url=url)

            truncated = len(text) > MAX_PAGE_CHARS
            if truncated:
                text = text[:MAX_PAGE_CHARS].rstrip()

            return {
                "ok": True,
                "url": url,
                "final_url": str(getattr(response, "url", current_url) or current_url),
                "title": title,
                "text": text,
                "truncated": truncated,
            }

        return _error("Maximum redirect limit exceeded.", url=url)

    except httpx.TimeoutException:
        return _error(
            f"Timed out after {REQUEST_TIMEOUT_SECONDS:.0f}s fetching the page.",
            url=url,
        )

    except httpx.HTTPStatusError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", "unknown")
        return _error(
            f"HTTP error {status} while fetching the page.",
            url=url,
        )

    except httpx.InvalidURL as exc:
        return _error(f"Invalid URL: {exc}", url=url)

    except httpx.RequestError as exc:
        return _error(
            f"Could not reach the page ({type(exc).__name__}): {exc}",
            url=url,
        )

    except Exception as exc:
        return _error(
            f"Unexpected error fetching page ({type(exc).__name__}): {exc}",
            url=url,
        )


# --------------------------------------------------------------------------- #
# Tool registry and schemas (OpenAI function-calling format)
# --------------------------------------------------------------------------- #
TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "web_search": web_search,
    "fetch_page": fetch_page,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web (DuckDuckGo). Returns titles, snippets and URLs. "
                "Snippets are leads only; use fetch_page to read a page before citing it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (1-10, default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Fetch a web page and return its readable text (about 4,000 characters). "
                "Only pages fetched successfully receive a citation number."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Absolute http(s) URL, ideally taken from web_search results.",
                    }
                },
                "required": ["url"],
            },
        },
    },
]


def execute_tool(name: str, arguments: str | dict[str, Any] | None) -> dict[str, Any]:
    """Run a tool by name with JSON-string or dict arguments. Never raises."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return _error(
            f"Unknown tool '{name}'. Available tools: {', '.join(TOOL_FUNCTIONS)}."
        )

    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return _error(f"Invalid tool arguments: not valid JSON ({exc}).")
    elif arguments is None:
        parsed = {}
    else:
        parsed = arguments

    if not isinstance(parsed, dict):
        return _error("Invalid tool arguments: expected a JSON object.")

    try:
        return function(**parsed)
    except TypeError as exc:
        return _error(f"Invalid tool arguments for '{name}': {exc}")
    except Exception as exc:  # last-resort guard so the agent never crashes
        return _error(f"Tool '{name}' failed ({type(exc).__name__}): {exc}")
    