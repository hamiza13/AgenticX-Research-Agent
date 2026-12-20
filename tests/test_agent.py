"""Tests for agent.py using a scripted fake LLM (no network, no API key)."""

import json

import openai
import pytest

import agent
import tools
from agent import MAX_STEPS, SourceRegistry, finalize_answer, run_agent
from tests.fakes import (
    FakeClient, FakeDDGS, FakeResponse, fake_http_get, html_page, make_api_error,
    text_response, tool_response,
)

URL_A = "https://example.test/a"
URL_B = "https://example.test/b"


def _tool_messages(call):
    return [m for m in call["messages"] if m["role"] == "tool"]


# ------------------------- tool selection & basics ------------------------- #
def test_answers_directly_when_llm_chooses_no_tools():
    client = FakeClient([text_response("Hello there.")])
    result = run_agent("Say hi", client)
    assert result.error is None
    assert result.steps_used == 0
    assert result.answer.startswith("Hello there.")
    assert "not supported by retrieved sources" in result.answer  # honest: nothing fetched
    # Both tools were offered; the LLM, not the code, chose none.
    assert {t["function"]["name"] for t in client.calls[0]["tools"]} == {"web_search", "fetch_page"}


def test_llm_selects_tools_and_arguments_and_executor_runs_them():
    executed = []

    def executor(name, arguments):
        executed.append((name, json.loads(arguments)))
        if name == "web_search":
            return {"ok": True, "results": [{"title": "T", "snippet": "S", "url": URL_A}]}
        return {"ok": True, "url": URL_A, "title": "A", "text": "Fact one.", "truncated": False}

    client = FakeClient([
        tool_response(("web_search", {"query": "fact"})),
        tool_response(("fetch_page", {"url": URL_A})),
        text_response("The fact is one [1]."),
    ])
    result = run_agent("What is the fact?", client, tool_executor=executor)
    assert executed == [("web_search", {"query": "fact"}), ("fetch_page", {"url": URL_A})]
    assert result.steps_used == 2
    assert result.sources == [(1, URL_A)]
    assert result.answer.endswith(f"Sources:\n[1] {URL_A}")
    # The fetch result handed back to the LLM carries its citation number.
    last_tool_msg = json.loads(_tool_messages(client.calls[2])[-1]["content"])
    assert last_tool_msg["citation_number"] == 1


# ------------------------------ multi-step --------------------------------- #
def test_multi_step_end_to_end_with_real_tools_and_mocked_network(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning([
        {"title": "A", "href": URL_A, "body": "snippet a"},
        {"title": "B", "href": URL_B, "body": "snippet b"},
    ]))
    monkeypatch.setattr(tools.httpx, "get", fake_http_get({
        URL_A: FakeResponse(html_page("Page A", "Alpha is first.")),
        URL_B: FakeResponse(html_page("Page B", "Beta is second.")),
    }))
    client = FakeClient([
        tool_response(("web_search", {"query": "greek letters"})),
        tool_response(("fetch_page", {"url": URL_A}), ("fetch_page", {"url": URL_B})),
        text_response("Alpha is first [1] and beta is second [2]. Both agree [1, 2]."),
    ])
    result = run_agent("Greek letters?", client)
    assert result.error is None
    assert result.steps_used == 3
    assert result.sources == [(1, URL_A), (2, URL_B)]
    assert "Alpha is first [1]" in result.answer
    assert result.answer.endswith(f"Sources:\n[1] {URL_A}\n[2] {URL_B}")
    assert not result.step_limit_reached


def test_duplicate_fetch_reuses_citation_number():
    def executor(name, arguments):
        return {"ok": True, "url": URL_A, "title": "A", "text": "x"}

    client = FakeClient([
        tool_response(("fetch_page", {"url": URL_A})),
        tool_response(("fetch_page", {"url": URL_A})),
        text_response("Claim [1]."),
    ])
    result = run_agent("q", client, tool_executor=executor)
    assert result.sources == [(1, URL_A)]


# ------------------------------ step limit --------------------------------- #
def test_max_steps_is_six():
    assert MAX_STEPS == 6


def test_hard_limit_never_executes_more_than_six_tools_and_forces_final_answer():
    calls = []

    def executor(name, arguments):
        calls.append(name)
        return {"ok": True, "url": URL_A, "title": "A", "text": "x"}

    # The LLM would happily keep calling tools forever.
    client = FakeClient(
        [tool_response(("fetch_page", {"url": URL_A}))] * MAX_STEPS
        + [text_response("Final answer from what was fetched [1].")]
    )
    result = run_agent("q", client, tool_executor=executor)
    assert len(calls) == MAX_STEPS == result.steps_used
    assert result.step_limit_reached is True
    assert "Final answer" in result.answer
    final_call = client.calls[-1]
    assert "tools" not in final_call  # no tools offered once the budget is spent
    assert "tool budget is exhausted" in final_call["messages"][-1]["content"]
    assert len(client.calls) == MAX_STEPS + 1


def test_parallel_calls_past_the_limit_are_skipped_not_executed():
    calls = []

    def executor(name, arguments):
        calls.append(arguments)
        return {"ok": True, "url": f"https://example.test/{len(calls)}", "title": "", "text": "x"}

    five_then_three = [tool_response(("fetch_page", {"url": f"https://u.test/{i}"})) for i in range(5)]
    client = FakeClient(
        five_then_three
        + [tool_response(*[("fetch_page", {"url": f"https://p.test/{i}"}) for i in range(3)])]
        + [text_response("Done [1].")]
    )
    result = run_agent("q", client, tool_executor=executor)
    assert len(calls) == 6 and result.steps_used == 6
    skipped = json.loads(_tool_messages(client.calls[-1])[-1]["content"])
    assert skipped["ok"] is False and "not executed" in skipped["error"]


def test_model_requesting_tools_after_limit_is_never_executed():
    calls = []

    def executor(name, arguments):
        calls.append(name)
        return {"ok": False, "error": "x"}

    client = FakeClient(
        [tool_response(("web_search", {"query": "q"}))] * MAX_STEPS
        + [tool_response(("web_search", {"query": "one more"}))]
    )
    result = run_agent("q", client, tool_executor=executor)
    assert len(calls) == MAX_STEPS
    assert "insufficient" in result.answer.lower()
    assert result.step_limit_reached


def test_failed_tool_calls_still_count_as_steps_so_loops_terminate():
    client = FakeClient(
        [tool_response(("nonexistent_tool", {}))] * MAX_STEPS + [text_response("Gave up.")]
    )
    result = run_agent("q", client)
    assert result.steps_used == MAX_STEPS
    assert "Gave up." in result.answer


# ------------------------------- citations --------------------------------- #
def test_search_snippet_urls_are_not_citable(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", FakeDDGS.returning(
        [{"title": "A", "href": URL_A, "body": "only a snippet"}]
    ))
    client = FakeClient([
        tool_response(("web_search", {"query": "x"})),
        text_response("Claim from a snippet [1]. Another [2]."),
    ])
    result = run_agent("q", client)
    assert result.sources == []
    assert "[1]" not in result.answer and "[2]" not in result.answer
    assert "removed" in result.answer
    assert "Sources:" not in result.answer
    assert URL_A not in result.answer


def test_failed_fetch_is_not_registered_or_citable(monkeypatch):
    monkeypatch.setattr(tools.httpx, "get", fake_http_get({URL_A: FakeResponse("", status_code=500)}))
    client = FakeClient([
        tool_response(("fetch_page", {"url": URL_A})),
        text_response("It says something [1]."),
    ])
    result = run_agent("q", client)
    assert result.sources == []
    assert "[1]" not in result.answer


def test_invented_citation_numbers_are_removed_but_valid_ones_kept():
    registry = SourceRegistry()
    registry.register(URL_A)
    answer, warnings = finalize_answer("True [1]. Made up [7]. Mixed [1, 9].", registry)
    assert "[7]" not in answer and "[9]" not in answer
    assert "True [1]." in answer and "Mixed [1]." in answer
    assert answer.endswith(f"Sources:\n[1] {URL_A}")
    assert warnings and "removed" in warnings[0]


def test_model_written_sources_section_is_replaced_by_verified_list():
    registry = SourceRegistry()
    registry.register(URL_A)
    registry.register(URL_B)
    model_text = "Claim [2].\n\nSources:\n[1] https://invented.test/fake\n[2] https://wrong.test/"
    answer, _ = finalize_answer(model_text, registry)
    assert "invented.test" not in answer and "wrong.test" not in answer
    assert answer.endswith(f"Sources:\n[2] {URL_B}")


def test_prose_starting_with_sources_word_is_not_truncated():
    registry = SourceRegistry()
    registry.register(URL_A)
    text = "Sources disagree on the date [1], but all agree on the place."
    answer, _ = finalize_answer(text, registry)
    assert "all agree on the place" in answer


def test_citation_format_and_numbering_are_consistent():
    registry = SourceRegistry()
    assert registry.register(URL_A) == 1
    assert registry.register(URL_B) == 2
    assert registry.register(URL_A) == 1
    assert registry.items() == [(1, URL_A), (2, URL_B)]
    answer, _ = finalize_answer("A [1]. B [2].", registry)
    assert answer.splitlines()[-3:] == ["Sources:", f"[1] {URL_A}", f"[2] {URL_B}"]


def test_insufficient_evidence_note_when_nothing_fetched():
    answer, warnings = finalize_answer("I could not find it.", SourceRegistry())
    assert "not supported by retrieved sources" in answer
    assert warnings


# ----------------------------- LLM error handling -------------------------- #
def test_invalid_api_key_gives_friendly_error():
    err = make_api_error(openai.AuthenticationError, "bad key", 401)
    result = run_agent("q", FakeClient([err]))
    assert result.answer == "" and "Invalid or unauthorised API key" in result.error


def test_rate_limit_is_retried_then_succeeds():
    sleeps = []
    err = make_api_error(openai.RateLimitError, "slow down", 429)
    client = FakeClient([err, err, text_response("ok")])
    result = run_agent("q", client, sleep=sleeps.append)
    assert result.error is None and result.answer.startswith("ok")
    assert sleeps == [2, 4]


def test_rate_limit_persisting_reports_error_without_crashing():
    err = make_api_error(openai.RateLimitError, "slow down", 429)
    client = FakeClient([err, err, err])
    result = run_agent("q", client, sleep=lambda _s: None)
    assert "rate limit" in result.error.lower()
    assert len(client.calls) == agent.RATE_LIMIT_RETRIES + 1


def test_connection_failure_gives_friendly_error():
    err = make_api_error(openai.APIConnectionError, "network unreachable")
    result = run_agent("q", FakeClient([err]))
    assert "Could not connect" in result.error


def test_generic_api_status_error():
    err = make_api_error(openai.APIStatusError, "server exploded", 503)
    assert "503" in run_agent("q", FakeClient([err])).error


def test_tool_use_failed_bad_request_is_retried():
    bad = make_api_error(openai.BadRequestError, "tool_use_failed: bad call", 400)
    client = FakeClient([bad, text_response("recovered")])
    assert run_agent("q", client, sleep=lambda _s: None).answer.startswith("recovered")


def test_other_bad_request_is_reported():
    bad = make_api_error(openai.BadRequestError, "context too long", 400)
    assert "rejected" in run_agent("q", FakeClient([bad])).error


def test_unexpected_exception_from_client_is_contained():
    result = run_agent("q", FakeClient([RuntimeError("weird")]))
    assert "weird" in result.error


def test_response_without_choices_is_handled():
    from types import SimpleNamespace
    result = run_agent("q", FakeClient([SimpleNamespace(choices=[])]))
    assert "unexpected response" in result.error


def test_empty_final_answer_is_reported():
    assert "empty final answer" in run_agent("q", FakeClient([text_response("   ")])).error


def test_blank_question_is_rejected_without_calling_llm():
    client = FakeClient([])
    assert run_agent("   ", client).error and client.calls == []


def test_error_midway_keeps_steps_and_sources_reported():
    def executor(name, arguments):
        return {"ok": True, "url": URL_A, "title": "", "text": "x"}

    err = make_api_error(openai.APIConnectionError, "dropped")
    client = FakeClient([tool_response(("fetch_page", {"url": URL_A})), err])
    result = run_agent("q", client, tool_executor=executor)
    assert result.error and result.steps_used == 1 and result.sources == [(1, URL_A)]


# ------------------------------ configuration ------------------------------ #
def test_build_client_requires_real_key(monkeypatch):
    monkeypatch.setattr(agent, "load_dotenv", lambda: None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(agent.AgentError, match="GROQ_API_KEY"):
        agent.build_client()
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    with pytest.raises(agent.AgentError):
        agent.build_client()


def test_build_client_uses_groq_endpoint_and_model(monkeypatch):
    monkeypatch.setattr(agent, "load_dotenv", lambda: None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key-123")
    client, model = agent.build_client()
    assert model == "openai/gpt-oss-120b"
    assert str(client.base_url).rstrip("/") == "https://api.groq.com/openai/v1"


def test_build_client_unknown_provider(monkeypatch):
    monkeypatch.setattr(agent, "load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "paid-service")
    with pytest.raises(agent.AgentError, match="LLM_PROVIDER"):
        agent.build_client()


def test_main_reports_missing_key_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(agent, "load_dotenv", lambda: None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert agent.main(["some", "question"]) == 1
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_main_prints_answer_and_step_count(monkeypatch, capsys):
    client = FakeClient([text_response("Answer text.")])
    monkeypatch.setattr(agent, "build_client", lambda: (client, "fake-model"))
    assert agent.main(["q"]) == 0
    out = capsys.readouterr().out
    assert "Answer text." in out and "[0/6 tool steps used]" in out
