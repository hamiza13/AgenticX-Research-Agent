"""Minimal stand-ins for third-party modules that are not installed locally.

These are used ONLY when the real package cannot be imported (for example in a
sandbox without network access). When ``httpx``, ``openai`` or ``ddgs`` are
installed, the real packages are used and nothing here is activated.
"""

from __future__ import annotations

import importlib
import sys
import types


def _make_httpx() -> types.ModuleType:
    mod = types.ModuleType("httpx")

    class HTTPError(Exception):
        pass

    class RequestError(HTTPError):
        pass

    class TransportError(RequestError):
        pass

    class TimeoutException(TransportError):
        pass

    class ConnectError(TransportError):
        pass

    class HTTPStatusError(HTTPError):
        def __init__(self, message, *, request=None, response=None):
            super().__init__(message)
            self.request, self.response = request, response

    class InvalidURL(Exception):
        pass

    def get(*_args, **_kwargs):
        raise RuntimeError("stub httpx.get called without a mock")

    for obj in (HTTPError, RequestError, TransportError, TimeoutException,
                ConnectError, HTTPStatusError, InvalidURL):
        setattr(mod, obj.__name__, obj)
    mod.get = get
    return mod


def _make_openai() -> types.ModuleType:
    mod = types.ModuleType("openai")

    class APIError(Exception):
        pass

    class APIConnectionError(APIError):
        pass

    class APITimeoutError(APIConnectionError):
        pass

    class APIStatusError(APIError):
        status_code = 500

    class BadRequestError(APIStatusError):
        status_code = 400

    class AuthenticationError(APIStatusError):
        status_code = 401

    class RateLimitError(APIStatusError):
        status_code = 429

    class OpenAI:
        def __init__(self, api_key=None, base_url=None, **_kwargs):
            self.api_key, self.base_url = api_key, base_url

    for obj in (APIError, APIConnectionError, APITimeoutError, APIStatusError,
                BadRequestError, AuthenticationError, RateLimitError, OpenAI):
        setattr(mod, obj.__name__, obj)
    return mod


def _make_ddgs() -> types.ModuleType:
    mod = types.ModuleType("ddgs")

    class DDGS:
        def text(self, *_args, **_kwargs):
            raise RuntimeError("stub DDGS.text called without a mock")

    mod.DDGS = DDGS
    return mod


def install_missing_stubs() -> list[str]:
    """Register stand-ins for missing modules; return the names that were stubbed."""
    stubbed = []
    for name, factory in (("httpx", _make_httpx), ("openai", _make_openai), ("ddgs", _make_ddgs)):
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = factory()
            stubbed.append(name)
    return stubbed
