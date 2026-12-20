"""Tests for tools.py (no network: DDGS and httpx.get are mocked)."""

import json

import httpx
import pytest

import tools
from tests.fakes import FakeDDGS, FakeResponse, fake_http_get, html_page


# ------------------------------ web_search --------------------------------- #
def test_web_search_returns_titles_snippets_and_exact_urls(monkeypatch):
    raw = [
        {"title": "Python", "href": "https://www.python.org/", "body": "Official site"},
        {"title": "Docs", "href": "https://docs.python.org/3/?q=1#frag", "body": "Documentation"},
    ]
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning(raw))
    result = tools.web_search("python")
    assert result["ok"] is True
    assert [r["url"] for r in result["results"]] == [
        "https://www.python.org/",
        "https://docs.python.org/3/?q=1#frag",  # exact URL preserved
    ]
    assert result["results"][0] == {
        "title": "Python", "snippet": "Official site", "url": "https://www.python.org/",
    }
    assert "cannot be cited" in result["note"]


def test_web_search_empty_results_is_handled(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning([]))
    result = tools.web_search("zzzz no results")
    assert result["ok"] is True
    assert result["results"] == []
    assert "No results" in result["message"]


def test_web_search_skips_items_without_url(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning([{"title": "x", "body": "y"}]))
    assert tools.web_search("q")["results"] == []


def test_web_search_network_failure_returns_error(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning(ConnectionError("network down")))
    result = tools.web_search("python")
    assert result["ok"] is False
    assert "network down" in result["error"] and "ConnectionError" in result["error"]


@pytest.mark.parametrize("bad", ["", "   ", None, 42])
def test_web_search_rejects_invalid_query(bad):
    result = tools.web_search(bad)
    assert result["ok"] is False and "query" in result["error"]


def test_web_search_clamps_max_results(monkeypatch):
    raw = [{"title": str(i), "href": f"https://e.test/{i}", "body": ""} for i in range(30)]
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning(raw))
    assert len(tools.web_search("q", max_results=999)["results"]) == tools.MAX_SEARCH_RESULTS
    assert len(tools.web_search("q", max_results="abc")["results"]) == tools.DEFAULT_SEARCH_RESULTS


def test_web_search_reports_missing_package(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", None)
    result = tools.web_search("q")
    assert result["ok"] is False and "ddgs" in result["error"]


# ------------------------------ fetch_page --------------------------------- #
def test_fetch_page_extracts_text_and_removes_noise(monkeypatch):
    url = "https://example.test/article"
    page = FakeResponse(html_page("Hello", "Readable article body."), url=url)
    monkeypatch.setattr(tools.httpx, "get", fake_http_get({url: page}))
    result = tools.fetch_page(url)
    assert result["ok"] is True
    assert result["url"] == url  # exact URL returned
    assert result["title"] == "Hello"
    assert "Readable article body." in result["text"]
    for noise in ("SCRIPT-NOISE", "NAV-NOISE", "HEADER-NOISE", "FOOTER-NOISE", "color:red"):
        assert noise not in result["text"]
    assert result["truncated"] is False


def test_extraction_strips_noise_even_without_a_main_element():
    html = (
        "<html><head><title>T</title></head><body>"
        "<nav>NAV-NOISE</nav><p>Real content.</p>"
        "<script>SCRIPT-NOISE()</script><style>STYLE-NOISE{}</style>"
        "<form>FORM-NOISE</form><aside>ASIDE-NOISE</aside><footer>FOOTER-NOISE</footer>"
        "</body></html>"
    )
    title, text = tools.extract_readable_text(html)
    assert title == "T"
    assert text == "Real content."


def test_fetch_page_truncates_to_about_4000_chars(monkeypatch):
    url = "https://example.test/long"
    body = "word " * 5000  # 25,000 chars
    monkeypatch.setattr(
        tools.httpx, "get", fake_http_get({url: FakeResponse(html_page("Long", body))})
    )
    result = tools.fetch_page(url)
    assert result["ok"] is True
    assert result["truncated"] is True
    assert len(result["text"]) <= tools.MAX_PAGE_CHARS == 4000


def test_fetch_page_short_page_not_truncated(monkeypatch):
    url = "https://example.test/short"
    monkeypatch.setattr(
        tools.httpx, "get", fake_http_get({url: FakeResponse(html_page("S", "tiny"))})
    )
    assert tools.fetch_page(url)["truncated"] is False


@pytest.mark.parametrize(
    "bad", ["", "   ", None, "example.com", "ftp://example.com/file", "http://", "javascript:alert(1)"]
)
def test_fetch_page_rejects_invalid_urls(bad):
    result = tools.fetch_page(bad)
    assert result["ok"] is False and "error" in result


def test_fetch_page_http_error(monkeypatch):
    url = "https://example.test/missing"
    monkeypatch.setattr(
        tools.httpx, "get", fake_http_get({url: FakeResponse("nope", status_code=404)})
    )
    result = tools.fetch_page(url)
    assert result["ok"] is False and "404" in result["error"]
    assert result["url"] == url


def test_fetch_page_timeout(monkeypatch):
    url = "https://example.test/slow"
    monkeypatch.setattr(
        tools.httpx, "get", fake_http_get({url: httpx.TimeoutException("too slow")})
    )
    result = tools.fetch_page(url)
    assert result["ok"] is False and "Timed out" in result["error"]


def test_fetch_page_unreachable_host(monkeypatch):
    monkeypatch.setattr(tools.httpx, "get", fake_http_get({}))  # raises ConnectError
    result = tools.fetch_page("https://unreachable.test/")
    assert result["ok"] is False and "Could not reach" in result["error"]


def test_fetch_page_rejects_non_text_content(monkeypatch):
    url = "https://example.test/file.pdf"
    page = FakeResponse("%PDF-1.4", content_type="application/pdf")
    monkeypatch.setattr(tools.httpx, "get", fake_http_get({url: page}))
    result = tools.fetch_page(url)
    assert result["ok"] is False and "Unsupported content type" in result["error"]


def test_fetch_page_page_with_no_text(monkeypatch):
    url = "https://example.test/empty"
    page = FakeResponse("<html><body><script>x()</script></body></html>")
    monkeypatch.setattr(tools.httpx, "get", fake_http_get({url: page}))
    result = tools.fetch_page(url)
    assert result["ok"] is False and "no readable text" in result["error"]


# ----------------------------- execute_tool -------------------------------- #
def test_execute_tool_unknown_tool():
    result = tools.execute_tool("delete_everything", "{}")
    assert result["ok"] is False and "Unknown tool" in result["error"]


def test_execute_tool_invalid_json():
    result = tools.execute_tool("web_search", "{not json")
    assert result["ok"] is False and "not valid JSON" in result["error"]


def test_execute_tool_non_object_arguments():
    assert tools.execute_tool("web_search", "[1, 2]")["ok"] is False


def test_execute_tool_missing_and_extra_arguments():
    assert "Invalid tool arguments" in tools.execute_tool("web_search", "{}")["error"]
    assert "Invalid tool arguments" in tools.execute_tool(
        "fetch_page", json.dumps({"url": "https://a.test", "bogus": 1})
    )["error"]


def test_execute_tool_dispatches_with_json_string(monkeypatch):
    monkeypatch.setattr(
        tools, "DDGS", FakeDDGS.returning([{"title": "t", "href": "https://e.test", "body": "b"}])
    )
    result = tools.execute_tool("web_search", json.dumps({"query": "hello"}))
    assert result["ok"] is True and result["results"][0]["url"] == "https://e.test"


def test_execute_tool_converts_unexpected_exception(monkeypatch):
    def boom(**_kwargs):
        raise ValueError("kaboom")

    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "web_search", boom)
    result = tools.execute_tool("web_search", '{"query": "x"}')
    assert result["ok"] is False and "kaboom" in result["error"]


def test_tool_schemas_expose_both_tools():
    names = {schema["function"]["name"] for schema in tools.TOOL_SCHEMAS}
    assert names == {"web_search", "fetch_page"} == set(tools.TOOL_FUNCTIONS)
