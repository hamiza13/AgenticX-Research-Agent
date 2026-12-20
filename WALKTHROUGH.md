# Recorded Walkthrough Script (3-5 minutes)

Everything below refers to features that exist in this repository. Commands marked **(live)** need your Groq key in `.env` and internet access; commands marked **(offline)** do not.

Before recording: activate the virtual environment, confirm `.env` has a real key, and keep the terminal font large. **Do not show the contents of `.env` on screen.**

---

## 1. Introduction (0:00-0:25)

"This is my AgenticX Tool-Using Research Agent. You give it a question, the LLM decides whether to search or read pages, and it returns an answer with citations that are checked against the pages it actually fetched. It is 100% free: Groq's free tier, DuckDuckGo and open-source libraries."

## 2. Architecture and project structure (0:25-1:00)

Run `ls` (or show the file tree).

"Two main files. `tools.py` holds the two tools and their schemas. `agent.py` holds the loop, the six-step limit, the source registry and citation verification. `tests/` has the offline suite."

## 3. Technology stack (1:00-1:20)

Show `requirements.txt`.

"OpenAI SDK pointed at Groq, model `openai/gpt-oss-120b`, `ddgs` for search, `httpx` plus BeautifulSoup for pages, `python-dotenv` for the key."

## 4. API configuration (1:20-1:40)

Show `.env.example` and `.gitignore` (not `.env`).

"The key lives in `.env`, which is git-ignored. Only the placeholder template is committed. The endpoint is `https://api.groq.com/openai/v1`; see `GROQ_BASE_URL` in `agent.py`."

## 5. web_search demonstration (1:40-2:00)

**(live)**
```bash
python -c "import tools, json; print(json.dumps(tools.web_search('python asyncio tutorial', 3), indent=2))"
```
"Titles, snippets and exact URLs. Snippets are leads only; they cannot be cited."

## 6. fetch_page demonstration (2:00-2:20)

**(live)**
```bash
python -c "import tools; r = tools.fetch_page('https://www.python.org/'); print(r['ok'], r['url'], len(r['text']), r['truncated'])"
```
"Readable text with scripts and navigation removed, capped at 4,000 characters, exact URL returned."

## 7-8. LLM tool selection and multi-step execution (2:20-3:20)

**(live)**
```bash
python agent.py "What are the main differences between TCP and UDP?"
```
Point at the `[step n/6]` lines as they print.

"I never told it which tool to use. The LLM chose to search, then chose which pages to fetch. Each fetched page gets a citation number."

## 9. Six-step hard limit (3:20-3:50)

Show `MAX_STEPS = 6` in `agent.py`, then run **(offline)**:
```bash
python -m tests.mock_demo | tail -25
```
"This bonus scenario uses a scripted model that never stops asking for tools. At step 6 the agent stops executing, removes the tools from the next request and forces a final answer. This is a mock, not a live run."

## 10. Inline citations and source URLs (3:50-4:15)

Return to the live answer's `Sources:` list.

"Numbers in the text map to exact fetched URLs. The list is generated from the registry, and any number the model invents is stripped."

## 11. Error handling (4:15-4:40)

**(offline)**
```bash
python -m pytest -q
```
"The suite covers bad URLs, 404s, timeouts, empty searches, invalid tool arguments, bad API keys, rate limits and the step limit, all with mocked network." Optionally, temporarily set a wrong key in `.env` and run once to show the friendly error.

## 12. Final example (4:40-5:00)

Show the final answer from the live run.

"Question in, tool use chosen by the model, claims cited to real fetched pages, and an honest note when evidence is insufficient. Thanks for watching."
