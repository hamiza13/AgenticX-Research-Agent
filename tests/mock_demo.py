"""Offline demonstration of the three README scenarios.

The LLM is a SCRIPTED fake and the web is MOCKED (fictional pages on
example.org), so this shows how the agent loop behaves and what its terminal
output looks like. It is NOT a live Groq or DuckDuckGo run.

    python -m tests.mock_demo
"""

from tests.fakes import (  # noqa: I001  (imported first: registers stand-ins if needed)
    FakeClient, FakeDDGS, FakeResponse, fake_http_get, html_page, text_response, tool_response,
)

import tools  # noqa: E402
from agent import MAX_STEPS, run_agent  # noqa: E402

PAGE_1 = "https://example.org/borrow-checker"
PAGE_2 = "https://example.org/ownership-rules"
PAGE_3 = "https://example.org/lifetimes"
BROKEN = "https://example.org/moved"


def show(title: str, question: str, client: FakeClient) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)
    print(f"Question: {question}\nModel: openai/gpt-oss-120b (SCRIPTED MOCK)\n")
    result = run_agent(question, client, log=print)
    print()
    print(result.answer if not result.error else f"Error: {result.error}")
    print(f"\n[{result.steps_used}/{MAX_STEPS} tool steps used]")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print()


def main() -> None:
    search_hits = [
        {"title": "The borrow checker", "href": PAGE_1, "body": "How the checker validates references."},
        {"title": "Ownership rules", "href": PAGE_2, "body": "Each value has one owner."},
        {"title": "Lifetimes explained", "href": PAGE_3, "body": "Lifetimes name reference scopes."},
    ]
    pages = {
        PAGE_1: FakeResponse(html_page(
            "The borrow checker",
            "The borrow checker is a compile-time analysis that rejects programs in which "
            "a reference could outlive the data it points to.")),
        PAGE_2: FakeResponse(html_page(
            "Ownership rules",
            "Every value has exactly one owner, and the value is dropped when the owner "
            "goes out of scope.")),
        PAGE_3: FakeResponse(html_page(
            "Lifetimes explained",
            "Lifetime annotations describe how long references are valid so the checker "
            "can compare them.")),
        BROKEN: FakeResponse("gone", status_code=404),
    }
    tools.httpx.get = fake_http_get(pages)

    # Example 1: normal query (one search, one fetch).
    tools.DDGS = FakeDDGS.returning(search_hits)
    show("EXAMPLE 1 - normal research query", "What does Rust's borrow checker do?", FakeClient([
        tool_response(("web_search", {"query": "Rust borrow checker what does it do"})),
        tool_response(("fetch_page", {"url": PAGE_1})),
        text_response(
            "The borrow checker is a compile-time analysis that rejects programs in which a "
            "reference could outlive the data it points to [1]."),
    ]))

    # Example 2: multi-step query (search + three fetches, one 404 along the way).
    show("EXAMPLE 2 - multi-step research query",
         "Explain how ownership and lifetimes work together in Rust.", FakeClient([
        tool_response(("web_search", {"query": "Rust ownership lifetimes borrow checker"})),
        tool_response(("fetch_page", {"url": BROKEN})),
        tool_response(("fetch_page", {"url": PAGE_2})),
        tool_response(("fetch_page", {"url": PAGE_3})),
        text_response(
            "Every value has exactly one owner and is dropped when that owner goes out of scope [1]. "
            "Lifetime annotations describe how long references stay valid, which lets the "
            "checker compare them [2]."),
    ]))

    # Example 3: empty search results, then insufficient-evidence answer.
    tools.DDGS = FakeDDGS.returning([])
    show("EXAMPLE 3 - empty search result", "What is the Zorblax-9 protocol?", FakeClient([
        tool_response(("web_search", {"query": "Zorblax-9 protocol"})),
        tool_response(("web_search", {"query": "Zorblax 9 protocol specification"})),
        text_response(
            "I could not find any information about a \"Zorblax-9 protocol\". Both searches "
            "returned no results and no page was fetched, so the evidence is insufficient to "
            "answer this question."),
    ]))

    # Bonus: the hard limit in action.
    tools.DDGS = FakeDDGS.returning(search_hits)
    endless = [tool_response(("web_search", {"query": f"more detail {i}"})) for i in range(MAX_STEPS)]
    show("EXAMPLE 4 (bonus) - hard six-step limit", "Keep researching forever.", FakeClient(
        endless + [text_response(
            "The step budget ran out before any page was fetched, so the evidence is "
            "insufficient to answer.")]))


if __name__ == "__main__":
    main()
