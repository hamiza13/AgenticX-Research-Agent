"""AgenticX Tool-Using Research Agent.

The LLM (Groq's ``openai/gpt-oss-120b`` through the OpenAI SDK) decides which
tool to call. This module only executes those calls, enforces the hard step
limit, keeps a source registry, and verifies citations in the final answer.

Usage:
    python agent.py "Your research question"
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import openai
from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOL_SCHEMAS, execute_tool

MAX_STEPS = 6  # hard cap on tool executions per research request
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
# Optional free fallback (selected with LLM_PROVIDER=gemini).
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODEL = "gemini-2.5-flash"
RATE_LIMIT_RETRIES = 2
PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "your_gemini_api_key_here"}

SYSTEM_PROMPT = f"""You are a careful research agent with two tools:
- web_search(query): returns titles, snippets and URLs (leads only, NOT citable).
- fetch_page(url): reads a page. Each successfully fetched page gets a citation number.

Rules:
1. Decide for yourself which tools to call and in what order. You may use at most {MAX_STEPS} tool calls in total, so be economical.
2. Base every factual claim on text returned by fetch_page. Never rely on memory or on search snippets alone.
3. Cite claims inline with the citation numbers from fetch_page results, e.g. [1] or [2]. Use only numbers you were given.
4. Do not write a Sources list; it is generated for you.
5. If a tool fails or evidence is missing, say so plainly. If you could not gather enough evidence, state that the evidence is insufficient instead of guessing.
"""

FORCE_FINAL_PROMPT = (
    "The tool budget is exhausted. Do not request any more tools. Write the final "
    "answer now using ONLY the pages already fetched, citing them inline as [n]. "
    "If that evidence is insufficient to answer fully, say so explicitly."
)


class AgentError(Exception):
    """A problem that stops the run, with a message safe to show the user."""


@dataclass
class SourceRegistry:
    """Maps successfully fetched URLs to stable citation numbers.

    Only pages fetched successfully are registered, so a search snippet can
    never be cited as though its page had been read.
    """

    _numbers: dict[str, int] = field(default_factory=dict)
    _titles: dict[str, str] = field(default_factory=dict)

    def register(self, url: str, title: str = "") -> int:
        if url not in self._numbers:
            self._numbers[url] = len(self._numbers) + 1
            self._titles[url] = title
        return self._numbers[url]

    def url_for(self, number: int) -> str | None:
        for url, num in self._numbers.items():
            if num == number:
                return url
        return None

    def items(self) -> list[tuple[int, str]]:
        return sorted((num, url) for url, num in self._numbers.items())

    def __len__(self) -> int:
        return len(self._numbers)


@dataclass
class AgentResult:
    answer: str
    steps_used: int
    sources: list[tuple[int, str]]
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    step_limit_reached: bool = False


# --------------------------------------------------------------------------- #
# Client / configuration
# --------------------------------------------------------------------------- #
def build_client() -> tuple[OpenAI, str]:
    """Create the OpenAI-SDK client for Groq (default) or Gemini (optional)."""
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "gemini":
        key_name, base_url, model = "GEMINI_API_KEY", GEMINI_BASE_URL, GEMINI_MODEL
    elif provider == "groq":
        key_name, base_url, model = "GROQ_API_KEY", GROQ_BASE_URL, GROQ_MODEL
    else:
        raise AgentError(f"Unknown LLM_PROVIDER '{provider}'. Use 'groq' or 'gemini'.")

    api_key = os.getenv(key_name, "").strip()
    if api_key in PLACEHOLDER_KEYS:
        raise AgentError(
            f"{key_name} is not set. Copy .env.example to .env and add your free API key."
        )
    return OpenAI(api_key=api_key, base_url=base_url), model


# --------------------------------------------------------------------------- #
# LLM call with error handling
# --------------------------------------------------------------------------- #
def _chat(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Call the chat API once (with limited retries) and validate the reply."""
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.2}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    last_problem = "unknown error"
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            response = client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise AgentError(f"Invalid or unauthorised API key: {exc}") from exc
        except openai.RateLimitError as exc:
            last_problem = f"rate limit reached: {exc}"
            if attempt < RATE_LIMIT_RETRIES:
                sleep(2 ** (attempt + 1))
                continue
            raise AgentError(f"The API {last_problem}. Wait a minute and try again.") from exc
        except openai.BadRequestError as exc:
            # Groq sometimes rejects a malformed tool call; a retry usually fixes it.
            if "tool_use_failed" in str(exc) and attempt < RATE_LIMIT_RETRIES:
                last_problem = f"model produced an invalid tool call: {exc}"
                continue
            raise AgentError(f"The API rejected the request: {exc}") from exc
        except openai.APIConnectionError as exc:
            raise AgentError(f"Could not connect to the LLM API: {exc}") from exc
        except openai.APIStatusError as exc:
            raise AgentError(
                f"LLM API error (status {getattr(exc, 'status_code', '?')}): {exc}"
            ) from exc
        except Exception as exc:
            raise AgentError(f"Unexpected LLM client error ({type(exc).__name__}): {exc}") from exc

        choices = getattr(response, "choices", None)
        if not choices or getattr(choices[0], "message", None) is None:
            raise AgentError("The LLM returned an unexpected response with no message.")
        return response

    raise AgentError(f"The LLM request failed after retries: {last_problem}")


# --------------------------------------------------------------------------- #
# Citation verification
# --------------------------------------------------------------------------- #
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SOURCES_HEADER_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?sources(?:\*\*)?[ \t]*(?::|$)",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_model_sources_section(text: str) -> str:
    """Remove a trailing 'Sources:' list written by the model (we generate our own)."""
    matches = list(_SOURCES_HEADER_RE.finditer(text))
    if not matches:
        return text
    last = matches[-1]
    tail_lines = [ln.strip() for ln in text[last.end():].splitlines() if ln.strip()]
    looks_like_list = all(
        ln.startswith(("[", "-", "*")) or ln[:1].isdigit() or "http" in ln for ln in tail_lines
    )
    return text[: last.start()].rstrip() if looks_like_list else text


def finalize_answer(text: str, registry: SourceRegistry) -> tuple[str, list[str]]:
    """Verify citations against the registry and append a generated Sources list.

    * Citation numbers that do not exist in the registry are removed.
    * The Sources list is built from the registry, never from model output.
    """
    warnings: list[str] = []
    body = _strip_model_sources_section(text or "").strip()
    removed = 0

    def _check(match: re.Match[str]) -> str:
        nonlocal removed
        numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        valid = [n for n in numbers if registry.url_for(n)]
        removed += len(numbers) - len(valid)
        return f"[{', '.join(map(str, valid))}]" if valid else ""

    body = _CITATION_RE.sub(_check, body)
    body = re.sub(r"[ \t]{2,}", " ", body).strip()
    if removed:
        warnings.append(
            f"{removed} citation(s) referenced sources that were never fetched and were removed."
        )

    cited = sorted({int(n) for m in _CITATION_RE.finditer(body) for n in re.split(r"\s*,\s*", m.group(1))})
    parts = [body]
    if len(registry) == 0:
        parts.append(
            "Note: no web page was successfully fetched, so this answer is not "
            "supported by retrieved sources."
        )
        warnings.append("No pages were fetched; the answer has no verified sources.")
    elif not cited:
        parts.append("Note: fetched pages were not cited in this answer.")
        warnings.append("The answer cited none of the fetched pages.")
    if removed:
        parts.append(f"Note: {removed} unsupported citation(s) were removed during verification.")
    if cited:
        lines = ["Sources:"] + [f"[{n}] {registry.url_for(n)}" for n in cited]
        parts.append("\n".join(lines))
    return "\n\n".join(p for p in parts if p), warnings


# --------------------------------------------------------------------------- #
# The agent loop
# --------------------------------------------------------------------------- #
def _assistant_message(message: Any) -> dict[str, Any]:
    """Rebuild the assistant turn as a plain dict (portable across providers)."""
    entry: dict[str, Any] = {"role": "assistant", "content": getattr(message, "content", None) or ""}
    calls = getattr(message, "tool_calls", None) or []
    if calls:
        entry["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
            for call in calls
        ]
    return entry


def _short(arguments: str | None, width: int = 90) -> str:
    text = (arguments or "{}").replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


def run_agent(
    question: str,
    client: Any,
    model: str = GROQ_MODEL,
    max_steps: int = MAX_STEPS,
    tool_executor: Callable[[str, Any], dict[str, Any]] = execute_tool,
    log: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> AgentResult:
    """Answer ``question``, letting the LLM choose tools, never exceeding ``max_steps``."""
    log = log or (lambda _msg: None)
    registry = SourceRegistry()
    steps = 0
    limit_reached = False

    if not isinstance(question, str) or not question.strip():
        return AgentResult("", 0, [], error="Please provide a non-empty research question.")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

    def _result(answer: str, error: str | None = None, extra: list[str] | None = None) -> AgentResult:
        return AgentResult(
            answer=answer,
            steps_used=steps,
            sources=registry.items(),
            warnings=extra or [],
            error=error,
            step_limit_reached=limit_reached,
        )

    try:
        while True:
            tools_allowed = steps < max_steps
            response = _chat(client, model, messages, TOOL_SCHEMAS if tools_allowed else None, sleep)
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []

            if not tool_calls:
                content = (getattr(message, "content", None) or "").strip()
                if not content:
                    return _result(
                        "", "The LLM returned an empty final answer.",
                    )
                answer, warnings = finalize_answer(content, registry)
                return _result(answer, extra=warnings)

            if not tools_allowed:
                # Tools were not offered, so this is a misbehaving model. Never execute.
                limit_reached = True
                answer, warnings = finalize_answer(
                    "The model kept requesting tools after the step limit, so no reliable "
                    "final answer could be produced. Evidence is insufficient.",
                    registry,
                )
                return _result(answer, extra=warnings)

            messages.append(_assistant_message(message))
            for call in tool_calls:
                name = call.function.name
                if steps >= max_steps:
                    limit_reached = True
                    result = {
                        "ok": False,
                        "error": f"Step limit of {max_steps} reached; this call was not executed.",
                    }
                    log(f"[skipped] {name} (step limit {max_steps} reached)")
                else:
                    steps += 1
                    log(f"[step {steps}/{max_steps}] {name}({_short(call.function.arguments)})")
                    result = tool_executor(name, call.function.arguments)
                    if name == "fetch_page" and result.get("ok"):
                        number = registry.register(result["url"], result.get("title", ""))
                        result["citation_number"] = number
                        log(f"    -> fetched OK, citation [{number}] {result['url']}")
                    elif result.get("ok"):
                        count = len(result.get("results", []))
                        log(f"    -> ok, {count} result(s)")
                    else:
                        log(f"    -> error: {result.get('error')}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

            if steps >= max_steps:
                limit_reached = True
                log(f"Step limit ({max_steps}) reached; forcing a final answer from fetched sources.")
                messages.append({"role": "user", "content": FORCE_FINAL_PROMPT})
    except AgentError as exc:
        return _result("", str(exc))
    except Exception as exc:  # never crash on an unforeseen problem
        return _result("", f"Unexpected error ({type(exc).__name__}): {exc}")


# --------------------------------------------------------------------------- #
# Command-line entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args).strip()
    if not question:
        try:
            question = input("Research question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNo question provided.", file=sys.stderr)
            return 2
    if not question:
        print("No question provided.", file=sys.stderr)
        return 2

    try:
        client, model = build_client()
    except AgentError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    print(f"Question: {question}\nModel: {model}\n")
    result = run_agent(question, client, model, log=print)
    print()
    if result.error:
        print(f"Error: {result.error}", file=sys.stderr)
        return 1
    print(result.answer)
    print(f"\n[{result.steps_used}/{MAX_STEPS} tool steps used]")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
