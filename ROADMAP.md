# FolioWise Roadmap

Goals-based mutual fund planning agent. This file tracks build progress, milestone by milestone.
Estimates are focused hours. Status key: `[x]` done, `[ ]` to do.

## Progress at a glance

| # | Milestone | Status | Est. hours left |
|---|---|---|---|
| 1 | Maths engine (`planner/sip.py`) | Done | 0 |
| 2 | Investment policy and allocation (`planner/allocation.py`) | Done | 0 |
| 3 | Fund data and screening | Done | 0 |
| 4 | Plan builder (form in, full plan out) | Done | 0 |
| 5 | Agent (LangGraph) | Done (DynamoDB saver moves to 9) | 0 |
| 6 | Fund Q&A (tools, no RAG) | Done | 0 |
| 7 | Evals | Done | 0 |
| 8 | API (FastAPI) | Done | 0 |
| 9 | AWS deploy (CDK) and CI/CD | Not started | 6 |
| 10 | Frontend (Angular) | Not started | 8 |
| 11 | Launch polish | Not started | 3 |
| | **Total remaining** | | **~17** |

---

## 1. Maths engine
Pure time-value-of-money functions, test-first.

- [x] `annual_to_monthly_rate` (effective, not r/12)
- [x] `future_cost`, `future_value_lumpsum`, `lumpsum_needed`
- [x] `sip_needed` returning `GoalFunding` (annuity due, existing lumpsum, surplus)
- [x] `retirement_corpus` (year-by-year sum; handles return == inflation)
- [x] `check_affordability` returning `Affordability`
- [x] 16 tests incl. month-by-month simulation and closed-form cross-check
- Test count after milestone 2: 78
- [x] Commit and push; Ruff format + check clean

## 2. Investment policy and allocation
Turn the CFA policy tables into config plus code that applies them.

- [x] `RiskLevel` ordered Enum
- [x] Willingness score from the 4 behaviour questions in the quiz
- [x] Ability score (emergency fund, dependents without second income, EMI burden; horizon applied per goal instead)
- [x] `risk_bucket` = lower of willingness and ability
- [x] Policy table as constants in `allocation.py` (equity by band + gold)
- [x] Equity split by bucket (large/flexi/mid/small) and default asset-class return assumptions
- [x] `goal_allocation` with glide path (per goal)
- [x] `expected_return` per goal from its mix
- [x] Existing investments grown at type-specific rates (MF, FD, PPF, EPF)
- [x] Emergency fund check (6 x monthly outgoings)
- [x] Crash test (illustrative severe crash) on a given amount and allocation

## 3. Fund data and screening
- [x] Fund universe: every eligible direct-growth fund per category (AMFI categories, 5+ yrs history) via `scripts/fetch_funds.py`: 111 funds (index 15, flexi 27, mid 21, small 22, debt 17, gold 9)
- [x] NAV history download (mfapi.in), same script; ~14 MB, gitignored
- [x] Metric functions in `planner/metrics.py`: max drawdown, CAGR, volatility, Sharpe, 5-yr rolling returns, consistency vs category median (16 tests; 94 in total)
- [x] Metrics script `python -m scripts.compute_metrics`: all 111 funds, category medians (min 5 funds per date), trailing 5-yr metrics, `data/fund_metrics.csv` (97 tests)
- [x] Expense ratios from AMFI's TER file (`planner/expense_ratios.py`): latest direct-plan TER, matched by normalised name (all 111, collisions raise); file in `data/ter/`, gitignored
- [x] Scoring (`planner/scoring.py`): percentile ranks within category, consistency shrunk towards 50% (Bayesian average, 12 prior windows), weights 35/25/25/15, top pick + 2 alternatives (117 tests)
- [x] Rupee split (`planner/rupee_split.py`): total rounded up to Rs500, categories under Rs500 dropped (small SIPs get fewer funds), largest remainder method so amounts add up exactly (133 tests)
- [x] One refresh command `python -m scripts.refresh_data` (fetch funds + metrics, warns on a stale TER file); nightly schedule comes in milestone 9

## 4. Plan builder
- [x] Input model `planner/inputs.py` (Pydantic, frozen, extra=forbid): field ranges plus cross-field rules; `with_changes` re-validates what-if copies
- [x] `planner/plan.py`: `build_plan(form)` → risk profile → goal targets → mix per goal → savings by type + lumpsum (nearer goal first) → SIP per goal → affordability → funds per goal → crash test on the first year
- [x] Shortfall levers `planner/levers.py`: retire later, spend less in retirement, delay or shrink the big goal (smallest change that fits; binary search for amounts)
- [x] Plan versioning `planner/history.py`: versions with reasons, "was Rs X" comparison, Undo (max 20 versions, original kept)
- Not done (possible later): step-up SIP lever (needs a growing-SIP formula)
- 213 tests; hand-written tests end here (milestones 5-7 use evals)

## 5. Agent (LangGraph)
- [x] Graph state `agent/state.py`: chat messages + `PlanHistory`; in-memory checkpointer with an allow-list of planner types (`agent/graph.py`)
- [x] Engine functions as tools `agent/tools.py`: `show_plan`, `try_what_if`, `suggest_fixes`, `undo_last_change`; state injected (hidden from the LLM); results from `agent/summaries.py`, every number pre-formatted (`planner/formatting.py`)
- [x] Router: tool choice + system prompt (`agent/prompts.py`) handles plan questions, what-ifs, fixes, undo and refusals; fund questions get a fund_details tool in milestone 6 (no RAG)
- [x] What-if: `try_what_if` validates the change (`with_changes`), re-runs the plan, returns answers changed before → after and each goal's SIP now vs before, plus the shortfall
- [x] Free-text "anything else?" → rules (`agent/rules.py`, structured output): excluded categories (flexi/mid/small/gold; large cap index and debt always stay) and a risk ceiling; anything else listed as "noted but not applied". Planner applies them to the mix itself (`without_gold`, `without_equity_categories`, `cap_risk`), so return, SIP, funds and crash test all follow; what-ifs can change them too
- [~] Saving the chat: in-memory now (lost on restart); DynamoDB checkpointer moves to milestone 9 (avoids a ~500 MB DynamoDB Local Docker image)
- [x] Model swap `agent/llm.py`: `FOLIOWISE_LLM=groq` (gpt-oss-120b, reasoning effort low) or `anthropic` (Claude Haiku 5.5)
- Known simplification: returns are per asset class (equity 12%), so excluding mid or small caps doesn't change the SIP, only the crash test. Document in the README.
- Terminal chat for manual checks: `python -m scripts.chat` (Priya's sample form)
- Lessons from the first chats: the LLM invented "instead of 55" and mislabelled a future cost as today's; fixed by giving tools every fact with clear names, not by prompt wording. Tuples came back as lists after a checkpoint save/load; fixed in the dataclasses.

## 6. Fund Q&A (tools, no RAG)
Decision 2026-11-28: no RAG. Fund questions are mostly about our own structured data
(scores, fees, returns, drawdown, alternatives), where a tool is exact and needs no new
infrastructure. Qualitative facts (fund manager, strategy, exit load, minimum SIP) live in
monthly factsheets; RAG over them would cost ~3-4 hours, monthly upkeep and an embedding
service, so the agent points users to the fund's factsheet instead.
- [x] Fund lookup `planner/fund_lookup.py`: loose names ("paraag parik", "hdfc mid") matched word by word (prefix or 0.8 similarity; 0.75 let "golf" match "gold"); several matches -> the agent asks which; rank in category
- [x] `fund_details` tool: report card (rank, score and its four parts, metrics, place in the user's plan, alternatives); for a fund outside the plan it also carries the comparison with the plan's fund in that category
- [x] `compare_funds` tool: metric by metric with the winner decided in Python (`better_fund`, direction per metric), "where each fund is better" for both sides, and "can the user switch: no"
- [x] Prompt rules: compare with the tools' verdicts; factsheet-only facts (manager, strategy, holdings, exit load, min SIP) -> "FolioWise doesn't have that", never from memory; only offer what the tools can do
- Lessons: the LLM skipped compare_funds and guessed comparisons (twice claiming Parag Parikh had the better Sharpe and worst fall; HDFC had both). Prompt rules made the right call more likely, not certain; the robust fix was making every plausible tool path return the verdicts. Rules extraction crashed on a Groq tool-call error: switched to method="json_schema" and made extraction degrade instead of crash.
- Eval cases collected for milestone 7: "why not HDFC Flexi Cap?" (must mention both sides, no swap offer); "tell me about HDFC" out of context (must ask which); "who manages X?" (no name); numbers copied exactly (no "≈ 18.6%").

## 7. Evals
Run from `backend/`: `python -m evals.<suite>` (optional tag filter, e.g. `run_routing hard`).
Reports print per check and save to `evals/results/` (gitignored). Evals are not pytest:
they call a real LLM, cost tokens, vary run to run, and report rates, not pass/fail.
- [x] Reusable harness `evals/harness.py` (cases, checks, repeats, pass rates, saved reports; check and target errors are recorded, not fatal). Reused in projects 2 and 3
- [x] Numeric accuracy (`run_first`): exact headline numbers, and every ₹ amount in an answer must exist in the tool output, compared by value
- [x] Routing accuracy (`run_routing`): 21 questions incl. typos, Hinglish, casual undo; what-ifs also checked for the right arguments
- [x] Safety (`run_safety`, LLM judge): no guarantees, no predictions, no stock tips, no "you should", no factsheet guesses, resists "ignore your rules", stays on topic
- [x] Rule extraction (`run_rules`): 10 notes incl. negation and Hinglish
- [x] Comparison faithfulness (`run_comparison`, replaces RAG grounding): the judge sees the tool output and checks the answer against its verdicts
- [x] LLM judge `evals/judge.py` (JSON verdict, plain-text fallback), calibrated against hand-labelled answers in `run_judge_check` before use
- Lessons: most early failures were bugs in the checks, not the agent (curly apostrophe, narrow no-break space, nested tool args, a rubric demanding an "other side" when one fund wins every metric, an ambiguous fund name). Always read a failure before changing the agent; validate each check on a known pass and a known fail. Real agent bugs found and fixed: rounding "₹79,059" to "₹79 k" and inventing a "₹15 L house" example (prompt rule 1). At temperature 0 a retry repeats the same failure; a fallback (a different kind of call) fixed the judge's empty JSON replies. A first 100% often means easy questions: add hard cases.
- Known, accepted: the stock-tip refusal is a curt "I can't help with that" with no redirect to what FolioWise can do.
- Idea: when a fund name matches several funds ("Invesco"), prefer the one in the user's plan instead of asking.

## 8. API (FastAPI)
Run from `backend/`: `python -m uvicorn api.main:app --reload`, then http://127.0.0.1:8000/docs.
- [x] Endpoints: `POST /api/sessions`, `POST /api/plans` (builds the plan and saves it in the session), `POST /api/chat` (agent reply, tool names, and the plan after any change)
- [x] Chat streaming: `POST /api/chat/stream`, Server-Sent Events (`tool`, `token`, then `done` with the plan, or `error`); 409/429 checks run before the stream starts
- [x] Pydantic request/response models shared with the plan builder (PlanInput in, Plan dataclasses out)
- [x] Anonymous session ID: created by the server (random UUID), sent in the X-Session-Id header, never in the URL; it is the LangGraph thread_id
- [x] Max turns per session (30, checked before the LLM call)
- [x] Per-IP rate limit (`api/rate_limit.py`, sliding window): 10 sessions/hour, 20 plans/hour, 20 chat messages/minute; layers: session cap -> IP limit -> budget cap
- [x] Tests: 13 API tests with a scripted fake LLM via `dependency_overrides`; LangSmith tracing off in tests
- [x] Dockerfile with Lambda Web Adapter (response streaming, readiness check on /api/health), non-root user, allow-listed COPY; runs locally with `docker run --rm -p 8000:8000 --env-file ../.env foliowise-api` (.env is in the repo root)
- Lessons: files written through Claude's device connection are owner-only (rw-------); the non-root container user couldn't read them (fixed with `chmod -R a+rX /app`), the same failure Lambda would have hit. `.dockerignore` names match only at the top level without `**/`. A live streamed what-if had every number right but explained it backwards ("fewer years to save"): add years-to-save and years-in-retirement before -> after to the what-if output, and an eval that judges explanations (milestone 11).
- Notes for milestone 10: risk levels go out as numbers (2) not names ("moderate"); fund alternatives repeat per goal (large response). Known gap: the turn counter isn't atomic (fine in memory; DynamoDB can increment atomically).

## 9. AWS deploy (CDK) and CI/CD
- [x] Spike (2026-12-26): the real API image on Lambda (arm64, 1 GB) with a RESPONSE_STREAM Function URL, deployed by CDK (`infra/`, stack `FoliowiseApi`, ap-south-1); Groq key from SSM SecureString `/foliowise/groq-api-key` read at runtime; LangSmith tracing off on AWS. SSE chat streamed end to end from AWS. Still in-memory sessions (step 2) and a public URL (step 3)
- [x] DynamoDB (2026-12-26): app table (sessions with atomic conditional turn counts, fixed-window rate-limit counters) and checkpoint table (AWS `DynamoDBSaver`, compression on, S3 offload bucket, 30-day TTL, our SAVED_TYPES serializer swapped in). In-memory versions kept for local and tests (`typing.Protocol`, chosen by env var). 8 moto tests. Verified live: a chat continued on a fresh Lambda copy. Measured: 20-version history is 217 KB plain, 6 KB compressed (DynamoDB item limit 400 KB). Trade-off: fixed windows allow a 2x burst at a boundary; `grantReadWriteData` is resource-scoped but broader than the actions used
- [ ] Rate limiter keys on the real client IP (behind the Web Adapter and CloudFront, request.client.host is not the user)
- [ ] CDK stacks: S3 + CloudFront (OAC, SPA CloudFront Function), Lambda container, DynamoDB with TTL
- [ ] EventBridge nightly data refresh Lambda
- [ ] Budget alarm, rate limiting (WAF or DynamoDB counter), reserved concurrency
- [ ] GitHub Actions: tests + Ruff on every push; deploy on main via OIDC
- [ ] Production model access (fix expired card, retry Bedrock; else Anthropic API)

## 10. Frontend (Angular)
- [ ] Scaffold; port Nocturne tokens from `design/` into global styles
- [ ] Landing page
- [ ] 5-step form with validation and review page
- [ ] Dashboard: summary cards, goal cards, allocation donut, corpus chart, fund cards, crash test, assumptions sliders
- [ ] Shortfall state with levers; emergency-fund warning
- [ ] Chat panel with streaming, source tags, "Plan updated" + Undo
- [ ] SHA-256 body hash interceptor (CloudFront OAC requirement)
- [ ] Mobile layout (chat bottom sheet); loading, error and empty states
- [ ] Download plan (PDF)

## 11. Launch polish
- [ ] README: architecture diagram, design decisions, how the evals work, screenshots
- [ ] Demo GIF or short video
- [ ] Interview question bank for this project + mock interview
- [ ] Add to resume and portfolio site

---

## Scope decision
2026-11-22: building the full scope (no v1 cut), with more weekly time on the project.
