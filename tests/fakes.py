"""Test doubles: a scripted LLM client, fake HTTP responses and fake search."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from tests.stubs import install_missing_stubs

STUBBED_MODULES = install_missing_stubs()

import httpx  # noqa: E402  (must come after stubs are installed)


# ----------------------------- fake LLM ------------------------------------ #
def text_response(content: str) -> Any:
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def tool_response(*calls: tuple[str, dict | str], content: str = "") -> Any:
    """Build an assistant reply requesting tools: ``("web_search", {"query": "x"})``."""
    tool_calls = []
    for index, (name, args) in enumerate(calls):
        raw = args if isinstance(args, str) else json.dumps(args)
        tool_calls.append(
            SimpleNamespace(
                id=f"call_{index}_{name}",
                type="function",
                function=SimpleNamespace(name=name, arguments=raw),
            )
        )
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    """Plays back scripted responses (or raises scripted exceptions) in order."""

    def __init__(self, script: list[Any], repeat_last: bool = False):
        self.script = list(script)
        self.repeat_last = repeat_last
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.script:
            raise AssertionError("FakeClient script exhausted")
        item = self.script[0] if (self.repeat_last and len(self.script) == 1) else self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def make_api_error(cls: type, message: str, status: int | None = None) -> Exception:
    """Instantiate real-or-stub openai exceptions without needing HTTP objects."""
    error = cls.__new__(cls)
    Exception.__init__(error, message)
    if status is not None:
        error.status_code = status
    return error


# ----------------------------- fake HTTP ----------------------------------- #
class FakeResponse:
    def __init__(self, text: str = "", status_code: int = 200,
                 content_type: str = "text/html; charset=utf-8", url: str = ""):
        self.text = text
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self.url = url

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"status {self.status_code}", request=None, response=self
            )


def html_page(title: str, body_text: str) -> str:
    return (
        f"<html><head><title>{title}</title><style>.x{{color:red}}</style>"
        "<script>var tracking = 'SCRIPT-NOISE';</script></head><body>"
        "<nav>NAV-NOISE menu</nav><header>HEADER-NOISE</header>"
        f"<main><h1>{title}</h1><p>{body_text}</p></main>"
        "<footer>FOOTER-NOISE</footer></body></html>"
    )


def fake_http_get(pages: dict[str, Any]):
    """Return a replacement for ``httpx.get`` serving ``pages`` (url -> FakeResponse/Exception)."""

    def _get(url, **_kwargs):
        outcome = pages.get(url)
        if outcome is None:
            raise httpx.ConnectError(f"no route to {url}")
        if isinstance(outcome, BaseException):
            raise outcome
        outcome.url = outcome.url or url
        return outcome

    return _get


class FakeDDGS:
    """Factory for a ``DDGS`` replacement returning fixed results or raising."""

    @staticmethod
    def returning(results: list[dict] | BaseException):
        class _DDGS:
            def text(self, query, max_results=10, **_kwargs):
                if isinstance(results, BaseException):
                    raise results
                return results[:max_results]

        return _DDGS
