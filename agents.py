"""
agents.py — Advanced LangGraph orchestration with self-correcting research loop.

Graph topology:
    START → Planner → Researcher ⟲ → Critic ─┐
                ↑                              │  (score < 85%)
                └──────────────────────────────┘
                                               │  (score ≥ 85%)
                                               ↓
                                          Synthesizer → END

Nodes:
  1. Planner      — Gemini Flash: 5 search queries (gap-filling on re-entry)
  2. Researcher   — Tavily + Playwright + Gemini Vision: deep page extraction
  3. Critic       — Gemini Flash: audits recency, diversity, completeness
  4. Synthesizer  — Claude Sonnet: final Markdown report with citations

State is persisted via LangGraph MemorySaver → SQLite, enabling resume.
"""

from __future__ import annotations

import json
import os
import textwrap
import time
from datetime import datetime
from typing import Any, Literal, TypedDict
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

# LangGraph
from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

# LangChain models
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

# Local tools
from tools import (
    browse_page,
    detect_captcha,
    score_url_authority,
    tavily_search,
    vision_extract,
)


# ═══════════════════════════════════════════════════════════════════════════
#  State Schema
# ═══════════════════════════════════════════════════════════════════════════

class ResearchState(TypedDict, total=False):
    """Full research mission state, checkpointed to SQLite."""

    # ── User input ──
    research_goal: str

    # ── Planner output ──
    research_plan: dict
    # {
    #   "queries": [...],
    #   "iteration": int,
    #   "gap_queries": [...],     # filled by Planner on re-entry after Critic
    # }

    # ── Researcher accumulator ──
    current_query_index: int
    raw_data_vault: list[dict]
    # Each entry:
    # {
    #   "source_url": str,
    #   "source_title": str,
    #   "domain": str,
    #   "content": str,
    #   "timestamp": str,          # ISO 8601
    #   "authority_score": float,
    #   "query_origin": str,
    # }

    visual_analysis: list[dict]
    # Each entry:
    # {
    #   "url": str,
    #   "screenshot_b64": str,
    #   "extracted_data": str,     # JSON or structured text from vision model
    #   "extraction_prompt": str,
    # }

    screenshots: list[dict]       # [{url, b64}] for UI gallery

    # ── Critic audit ──
    critique_log: list[dict]
    # Each entry:
    # {
    #   "iteration": int,
    #   "overall_score": float,    # 0–100
    #   "recency_score": float,
    #   "diversity_score": float,
    #   "completeness_score": float,
    #   "issues": list[str],
    #   "gaps": list[str],
    #   "verdict": "pass" | "fail",
    # }

    # ── Synthesizer output ──
    final_markdown: str
    final_report: str              # alias used by the UI

    # ── Error log (middleware) ──
    error_log: list[dict]
    # Each entry:
    # {
    #   "url": str,
    #   "error_type": str,       # "CAPTCHA", "HTTP_ERROR", "TIMEOUT", etc.
    #   "message": str,
    #   "timestamp": str,
    # }

    # ── Observability ──
    thought_trace: list[dict]      # [{agent, message, timestamp}]
    iteration_count: int
    max_iterations: int            # safety cap (default 3)


# ═══════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _trace(state: dict, agent: str, message: str) -> list[dict]:
    """Append a timestamped entry to the thought_trace list."""
    existing = list(state.get("thought_trace") or [])
    existing.append({
        "agent": agent,
        "message": message,
        "timestamp": time.time(),
    })
    return existing


def _log_error(state: dict, url: str, error_type: str, message: str) -> list[dict]:
    """Append to the error log without crashing."""
    existing = list(state.get("error_log") or [])
    existing.append({
        "url": url,
        "error_type": error_type,
        "message": message[:500],
        "timestamp": datetime.utcnow().isoformat(),
    })
    return existing


def _parse_json(raw: str) -> Any:
    """Extract a JSON object or array from an LLM response, tolerant of markdown."""
    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts[1:]:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  Model Factories
# ═══════════════════════════════════════════════════════════════════════════

def _gemini_flash() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def _gemini_pro() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        temperature=0.4,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def _claude_sonnet() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-3-5-sonnet-20241022",
        temperature=0.4,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=8192,
    )


def _get_writer_model():
    """Use Claude if key is available, otherwise fall back to Gemini Pro."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return _claude_sonnet()
    return _gemini_pro()


# ═══════════════════════════════════════════════════════════════════════════
#  NODE 1 — Planner
# ═══════════════════════════════════════════════════════════════════════════

PLANNER_SYSTEM = textwrap.dedent("""\
    You are a research planning agent. Given a research goal, produce
    exactly 5 highly specific web search queries that will comprehensively
    cover the topic. Return ONLY a JSON array of 5 strings.

    Guidelines:
    • Each query targets a DIFFERENT facet (definition, recent news,
      data/statistics, expert opinion, comparison/alternatives).
    • Include temporal qualifiers like "2025" or "2026" where relevant
      to ensure fresh results.
    • Prefer specific, long-tail queries over vague ones.
    • If a critique log is provided, generate GAP-FILLING queries that
      specifically address the identified gaps and issues.

    Example output:
    ["query one", "query two", "query three", "query four", "query five"]
""")


def planner_node(state: ResearchState) -> dict:
    """Decompose the research goal into 5 search queries.

    On re-entry (after Critic fail), generates gap-filling queries instead.
    """
    goal = state["research_goal"]
    critique_log = state.get("critique_log", [])
    iteration = state.get("iteration_count", 0)
    llm = _gemini_flash()

    # Build prompt — include critique context if this is a re-plan
    user_prompt = f"Research goal: {goal}"

    if critique_log:
        latest_critique = critique_log[-1]
        gaps = latest_critique.get("gaps", [])
        issues = latest_critique.get("issues", [])
        user_prompt += (
            f"\n\n⚠️ CRITIQUE FEEDBACK (iteration {iteration}):\n"
            f"Score: {latest_critique.get('overall_score', 0)}/100\n"
            f"Issues: {json.dumps(issues)}\n"
            f"Knowledge Gaps: {json.dumps(gaps)}\n\n"
            "Generate 5 NEW gap-filling queries that specifically address "
            "these gaps. Do NOT repeat previous queries."
        )

        # Append previous queries for de-duplication
        prev_plan = state.get("research_plan", {})
        prev_queries = prev_plan.get("queries", []) + prev_plan.get("gap_queries", [])
        if prev_queries:
            user_prompt += f"\n\nPrevious queries (DO NOT REPEAT): {json.dumps(prev_queries)}"

    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=user_prompt),
    ]

    response = llm.invoke(messages)
    queries = _parse_json(response.content)

    if not isinstance(queries, list) or len(queries) == 0:
        queries = [goal]
    queries = queries[:5]

    # Track which are gap-fill vs original
    plan = dict(state.get("research_plan", {}))
    if critique_log:
        plan["gap_queries"] = plan.get("gap_queries", []) + queries
        trace = _trace(state, "🗺️ Planner", f"Gap-fill iteration {iteration + 1}: generated {len(queries)} corrective queries")
    else:
        plan["queries"] = queries
        plan["gap_queries"] = []
        plan["iteration"] = 0
        trace = _trace(state, "🗺️ Planner", f"Decomposed goal into {len(queries)} queries:")

    for i, q in enumerate(queries, 1):
        trace = _trace({**state, "thought_trace": trace}, "🗺️ Planner", f"  Q{i}: {q}")

    return {
        "research_plan": plan,
        "current_query_index": 0,
        "thought_trace": trace,
        # Don't reset vault/screenshots on re-plan — accumulate
    }


# ═══════════════════════════════════════════════════════════════════════════
#  NODE 2 — Researcher
# ═══════════════════════════════════════════════════════════════════════════

EXTRACT_SYSTEM = textwrap.dedent("""\
    You are an extraction assistant. Given the raw text content from a web
    page and a research query, extract the most relevant facts, data points,
    quotes, and insights. Be concise but thorough. Return a bulleted list
    of key findings. Include the source URL for citation.

    IMPORTANT: Focus on 2025-2026 relevant data. Flag any information that
    appears outdated.
""")

VISION_PROMPT_TEMPLATE = textwrap.dedent("""\
    Analyze this screenshot from a web page. Extract ALL structured data visible:
    - Charts/graphs: describe axes, trends, key data points
    - Tables: extract rows/columns as JSON
    - Pricing: extract tiers, features, prices
    - Infographics: list all data points with labels
    - Statistics: extract all numbers with their context

    Return the extracted data as structured JSON where possible.
    If no structured data is visible, describe the key visual content.
""")


def researcher_node(state: ResearchState) -> dict:
    """Execute searches, browse top 3 authoritative pages, extract with vision."""

    plan = state.get("research_plan", {})
    critique_log = state.get("critique_log", [])

    # Use gap queries if we're in a correction loop, otherwise original
    if critique_log and plan.get("gap_queries"):
        all_queries = plan["gap_queries"]
    else:
        all_queries = plan.get("queries", [])

    idx = state.get("current_query_index", 0)
    vault = list(state.get("raw_data_vault") or [])
    visual = list(state.get("visual_analysis") or [])
    screenshots = list(state.get("screenshots") or [])
    errors = list(state.get("error_log") or [])

    if idx >= len(all_queries):
        trace = _trace(state, "🔬 Researcher", "All queries processed.")
        return {"thought_trace": trace, "current_query_index": idx}

    query = all_queries[idx]
    trace = _trace(state, "🔬 Researcher", f"━━━ Query {idx+1}/{len(all_queries)}: \"{query}\" ━━━")

    # ── Step 1: Tavily broad search ──
    search_data = tavily_search(query, max_results=5)
    results = search_data.get("results", [])
    answer = search_data.get("answer", "")

    if search_data.get("error"):
        errors = _log_error(
            {**state, "error_log": errors},
            "", "SEARCH_ERROR", search_data["error"],
        )
        trace = _trace(
            {**state, "thought_trace": trace},
            "🔬 Researcher",
            f"⚠️ Search error: {search_data['error'][:100]}",
        )
    else:
        trace = _trace(
            {**state, "thought_trace": trace},
            "🔬 Researcher",
            f"Found {len(results)} results" + (" (AI summary available)" if answer else ""),
        )

    # Store Tavily AI answer as a vault entry
    if answer:
        vault.append({
            "source_url": "tavily_ai_summary",
            "source_title": f"AI Summary for: {query}",
            "domain": "tavily.com",
            "content": answer,
            "timestamp": datetime.utcnow().isoformat(),
            "authority_score": 0.7,
            "query_origin": query,
        })

    # ── Step 2: Rank by authority and browse top 3 ──
    scored_results = []
    for r in results:
        url = r.get("url", "")
        authority = score_url_authority(url)
        scored_results.append({**r, "authority": authority})
    scored_results.sort(key=lambda x: x["authority"], reverse=True)

    top_urls = scored_results[:3]
    llm = _gemini_flash()

    for rank, result in enumerate(top_urls, 1):
        url = result.get("url", "")
        if not url:
            continue

        trace = _trace(
            {**state, "thought_trace": trace},
            "🔬 Researcher",
            f"  [{rank}/3] Browsing (authority={result['authority']:.2f}): {url[:80]}",
        )

        try:
            page_dict, screenshot_b64 = browse_page(
                url,
                timeout_ms=25_000,
                wait_for_network_idle=True,
            )

            # ── Error Handling Middleware ──

            # CAPTCHA detected → log and pivot
            if page_dict.get("captcha_detected"):
                errors = _log_error(
                    {**state, "error_log": errors},
                    url, "CAPTCHA",
                    f"CAPTCHA/bot-wall detected (signals: {page_dict.get('captcha_signals', [])})",
                )
                trace = _trace(
                    {**state, "thought_trace": trace},
                    "🔬 Researcher",
                    f"  🛡️ CAPTCHA detected at {url[:60]} — pivoting to next URL",
                )
                continue

            # HTTP 4xx/5xx → log and pivot
            status = page_dict.get("status_code", 0)
            if status >= 400:
                errors = _log_error(
                    {**state, "error_log": errors},
                    url, "HTTP_ERROR",
                    f"HTTP {status}",
                )
                trace = _trace(
                    {**state, "thought_trace": trace},
                    "🔬 Researcher",
                    f"  ⚠️ HTTP {status} at {url[:60]} — pivoting to next URL",
                )
                continue

            # Page error (timeout, etc.) → log and pivot
            if page_dict.get("error"):
                errors = _log_error(
                    {**state, "error_log": errors},
                    url, "TIMEOUT",
                    page_dict["error"],
                )
                trace = _trace(
                    {**state, "thought_trace": trace},
                    "🔬 Researcher",
                    f"  ⚠️ Page error: {page_dict['error'][:80]} — pivoting",
                )
                continue

            # ── Successful page load ──

            # Store screenshot for UI
            if screenshot_b64:
                screenshots.append({"url": url, "b64": screenshot_b64})

            # ── Text extraction via LLM ──
            if page_dict.get("text_content"):
                domain = urlparse(url).netloc.replace("www.", "")
                extract_messages = [
                    SystemMessage(content=EXTRACT_SYSTEM),
                    HumanMessage(content=(
                        f"Query: {query}\n"
                        f"Source URL: {url}\n"
                        f"Page Title: {page_dict.get('title', 'N/A')}\n\n"
                        f"Page Content:\n{page_dict['text_content'][:8000]}"
                    )),
                ]

                extract_resp = llm.invoke(extract_messages)

                vault.append({
                    "source_url": url,
                    "source_title": page_dict.get("title", ""),
                    "domain": domain,
                    "content": extract_resp.content,
                    "timestamp": datetime.utcnow().isoformat(),
                    "authority_score": result["authority"],
                    "query_origin": query,
                })

                trace = _trace(
                    {**state, "thought_trace": trace},
                    "🔬 Researcher",
                    f"  ✅ Extracted insights from: {page_dict.get('title', url)[:55]}",
                )

            # ── Vision extraction from screenshot ──
            if screenshot_b64:
                trace = _trace(
                    {**state, "thought_trace": trace},
                    "🔬 Researcher",
                    f"  👁️ Running vision extraction on screenshot...",
                )

                vision_result = vision_extract(
                    screenshot_b64,
                    VISION_PROMPT_TEMPLATE,
                    source_url=url,
                )

                if vision_result.get("extracted_data") and not vision_result.get("error"):
                    visual.append({
                        "url": url,
                        "screenshot_b64": screenshot_b64,
                        "extracted_data": vision_result["extracted_data"],
                        "extraction_prompt": VISION_PROMPT_TEMPLATE[:100],
                    })
                    trace = _trace(
                        {**state, "thought_trace": trace},
                        "🔬 Researcher",
                        f"  👁️ Vision data captured ({len(vision_result['extracted_data'])} chars)",
                    )
                elif vision_result.get("error"):
                    trace = _trace(
                        {**state, "thought_trace": trace},
                        "🔬 Researcher",
                        f"  ⚠️ Vision extraction error: {vision_result['error'][:80]}",
                    )

        except Exception as exc:
            errors = _log_error(
                {**state, "error_log": errors},
                url, "EXCEPTION",
                str(exc),
            )
            trace = _trace(
                {**state, "thought_trace": trace},
                "🔬 Researcher",
                f"  ⚠️ Unexpected error for {url[:50]}: {str(exc)[:80]} — pivoting",
            )

    trace = _trace(
        {**state, "thought_trace": trace},
        "🔬 Researcher",
        f"Query {idx+1}/{len(all_queries)} complete — vault now has {len(vault)} entries.",
    )

    return {
        "raw_data_vault": vault,
        "visual_analysis": visual,
        "screenshots": screenshots,
        "error_log": errors,
        "current_query_index": idx + 1,
        "thought_trace": trace,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  NODE 3 — Critic
# ═══════════════════════════════════════════════════════════════════════════

CRITIC_SYSTEM = textwrap.dedent("""\
    You are a research quality auditor. Evaluate the research vault against
    three criteria and return a JSON object:

    {
        "recency_score": <0-100>,       // Are sources from 2025-2026?
        "diversity_score": <0-100>,     // How many unique domains/perspectives?
        "completeness_score": <0-100>,  // Does the data fully cover the goal?
        "overall_score": <0-100>,       // Weighted average
        "issues": ["issue1", ...],      // Specific problems found
        "gaps": ["gap1", ...],          // Knowledge gaps that need filling
        "verdict": "pass" | "fail"      // pass if overall >= 85
    }

    Scoring guidelines:
    • Recency: Penalise heavily if most sources lack 2025/2026 dates.
    • Diversity: Penalise if >50% of sources share the same domain.
    • Completeness: Check if ALL facets of the research goal are covered.
    • Overall = 0.3 * recency + 0.3 * diversity + 0.4 * completeness.
    • Verdict: "pass" if overall >= 85, "fail" otherwise.

    Return ONLY the JSON object, no other text.
""")


def critic_node(state: ResearchState) -> dict:
    """Audit the research vault for quality, recency, and diversity."""
    vault = state.get("raw_data_vault", [])
    visual = state.get("visual_analysis", [])
    goal = state["research_goal"]
    iteration = state.get("iteration_count", 0)

    trace = _trace(state, "🔍 Critic", f"Auditing research vault ({len(vault)} text entries, {len(visual)} visual entries)...")

    # Prepare vault summary for the Critic
    vault_summary_parts = [f"Research Goal: {goal}\n"]

    domains_seen = set()
    for entry in vault:
        domain = entry.get("domain", "unknown")
        domains_seen.add(domain)
        vault_summary_parts.append(
            f"• [{entry.get('source_title', 'Untitled')}] ({domain}) "
            f"— authority: {entry.get('authority_score', 0):.2f}\n"
            f"  Content preview: {entry.get('content', '')[:300]}\n"
        )

    vault_summary_parts.append(f"\nUnique domains: {len(domains_seen)} — {', '.join(sorted(domains_seen))}")
    vault_summary_parts.append(f"Visual extractions: {len(visual)}")

    vault_summary = "\n".join(vault_summary_parts)

    llm = _gemini_flash()
    messages = [
        SystemMessage(content=CRITIC_SYSTEM),
        HumanMessage(content=vault_summary),
    ]

    response = llm.invoke(messages)
    critique = _parse_json(response.content)

    # Fallback if LLM didn't return valid JSON
    if not isinstance(critique, dict):
        critique = {
            "recency_score": 60,
            "diversity_score": 60,
            "completeness_score": 60,
            "overall_score": 60,
            "issues": ["Could not parse critique response"],
            "gaps": ["Unable to assess — manual review needed"],
            "verdict": "fail",
        }

    # Ensure verdict is consistent with score
    overall = critique.get("overall_score", 0)
    critique["verdict"] = "pass" if overall >= 85 else "fail"
    critique["iteration"] = iteration

    critique_log = list(state.get("critique_log") or [])
    critique_log.append(critique)

    verdict_emoji = "✅" if critique["verdict"] == "pass" else "❌"
    trace = _trace(
        {**state, "thought_trace": trace},
        "🔍 Critic",
        f"{verdict_emoji} Audit complete — Overall: {overall}/100 "
        f"(Recency: {critique.get('recency_score')}, "
        f"Diversity: {critique.get('diversity_score')}, "
        f"Completeness: {critique.get('completeness_score')})",
    )

    if critique.get("issues"):
        for issue in critique["issues"][:5]:
            trace = _trace(
                {**state, "thought_trace": trace},
                "🔍 Critic",
                f"  ⚡ Issue: {issue}",
            )

    if critique.get("gaps"):
        for gap in critique["gaps"][:5]:
            trace = _trace(
                {**state, "thought_trace": trace},
                "🔍 Critic",
                f"  📌 Gap: {gap}",
            )

    new_iteration = iteration + 1

    return {
        "critique_log": critique_log,
        "iteration_count": new_iteration,
        "thought_trace": trace,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  NODE 4 — Synthesizer
# ═══════════════════════════════════════════════════════════════════════════

SYNTHESIZER_SYSTEM = textwrap.dedent("""\
    You are a senior research analyst and technical writer. Synthesize
    ALL provided research data into a comprehensive, well-structured
    Markdown research report.

    STRICT FORMATTING REQUIREMENTS:
    1. Start with a descriptive title using # heading.
    2. Follow with an EXECUTIVE SUMMARY (3-5 sentences, bolded key findings).
    3. Organize into 4-6 logical sections with ## headings.
    4. EVERY factual claim MUST have an inline hyperlinked citation:
       [Source Title](https://url) — not just a URL, a proper link.
    5. Include data points, statistics, and direct quotes where available.
    6. If visual/chart data was extracted, integrate it as tables or
       formatted data blocks.
    7. End with a "## Key Takeaways" section (5-7 bullet points).
    8. End with a "## Sources" section listing ALL cited URLs.
    9. Write in a professional, objective, analytical tone.
    10. Target 1000-2000 words for thoroughness.
""")


def synthesizer_node(state: ResearchState) -> dict:
    """Compile all research into a final Markdown report."""
    trace = _trace(state, "✍️ Synthesizer", "Compiling final report from all research data…")

    vault = state.get("raw_data_vault", [])
    visual = state.get("visual_analysis", [])
    critique_log = state.get("critique_log", [])
    error_log = state.get("error_log", [])
    goal = state["research_goal"]

    # ── Build comprehensive context for the writer ──
    context_parts = [f"# Research Goal\n{goal}\n"]

    # Text vault entries
    context_parts.append("# Research Data Vault\n")
    for i, entry in enumerate(vault, 1):
        context_parts.append(
            f"## Entry {i}: {entry.get('source_title', 'Untitled')}\n"
            f"- URL: {entry.get('source_url', 'N/A')}\n"
            f"- Domain: {entry.get('domain', 'N/A')}\n"
            f"- Authority: {entry.get('authority_score', 0):.2f}\n"
            f"- Query: {entry.get('query_origin', 'N/A')}\n\n"
            f"{entry.get('content', '')}\n"
        )

    # Visual analysis data
    if visual:
        context_parts.append("\n# Visual Analysis Data\n")
        for i, v in enumerate(visual, 1):
            context_parts.append(
                f"## Visual {i} from {v.get('url', 'Unknown')}\n"
                f"Extracted data:\n{v.get('extracted_data', 'N/A')}\n"
            )

    # Quality critique summary
    if critique_log:
        latest = critique_log[-1]
        context_parts.append(
            f"\n# Quality Audit Summary\n"
            f"- Final Score: {latest.get('overall_score', 0)}/100\n"
            f"- Iterations: {len(critique_log)}\n"
            f"- Remaining gaps: {json.dumps(latest.get('gaps', []))}\n"
        )

    # Error summary
    if error_log:
        context_parts.append(
            f"\n# Errors Encountered ({len(error_log)} total)\n"
        )
        for e in error_log[:10]:
            context_parts.append(
                f"- [{e.get('error_type')}] {e.get('url', 'N/A')}: {e.get('message', '')[:100]}\n"
            )

    context_block = "\n".join(context_parts)

    # ── Invoke writer model ──
    writer_llm = _get_writer_model()
    messages = [
        SystemMessage(content=SYNTHESIZER_SYSTEM),
        HumanMessage(content=f"Here is ALL the research data:\n\n{context_block}"),
    ]

    response = writer_llm.invoke(messages)
    report = response.content.strip()

    trace = _trace(
        {**state, "thought_trace": trace},
        "✍️ Synthesizer",
        f"Report generated — {len(report)} characters, {len(report.splitlines())} lines.",
    )

    return {
        "final_markdown": report,
        "final_report": report,     # alias for UI compatibility
        "thought_trace": trace,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Edge Logic — Conditional Routing
# ═══════════════════════════════════════════════════════════════════════════

def should_continue_research(state: ResearchState) -> Literal["researcher", "critic"]:
    """Route: more queries → researcher, all done → critic."""
    plan = state.get("research_plan", {})
    critique_log = state.get("critique_log", [])
    idx = state.get("current_query_index", 0)

    if critique_log and plan.get("gap_queries"):
        queries = plan["gap_queries"]
    else:
        queries = plan.get("queries", [])

    if idx < len(queries):
        return "researcher"
    return "critic"


def should_replan_or_synthesize(state: ResearchState) -> Literal["planner", "synthesizer"]:
    """Route after Critic: fail + under max → planner, otherwise → synthesizer."""
    critique_log = state.get("critique_log", [])
    iteration_count = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)

    if not critique_log:
        return "synthesizer"

    latest = critique_log[-1]
    verdict = latest.get("verdict", "pass")

    if verdict == "fail" and iteration_count < max_iterations:
        return "planner"

    return "synthesizer"


# ═══════════════════════════════════════════════════════════════════════════
#  Graph Construction
# ═══════════════════════════════════════════════════════════════════════════

def build_research_graph(*, use_persistence: bool = True, checkpointer=None):
    """
    Construct and compile the advanced research graph.

    Flow:
        START → Planner → Researcher ⟲ → Critic ─┐
                  ↑                                │ (fail + under max)
                  └────────────────────────────────┘
                                                   │ (pass or max reached)
                                                   ↓
                                              Synthesizer → END

    Parameters
    ----------
    use_persistence : bool
        Whether to enable state checkpointing.
    checkpointer : optional
        An external LangGraph checkpointer instance (e.g. SqliteSaver).
        If None and use_persistence=True, falls back to MemorySaver (in-memory).
    """
    graph = StateGraph(ResearchState)

    # Nodes
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("synthesizer", synthesizer_node)

    # Edges
    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")

    graph.add_conditional_edges(
        "researcher",
        should_continue_research,
        {
            "researcher": "researcher",
            "critic": "critic",
        },
    )

    graph.add_conditional_edges(
        "critic",
        should_replan_or_synthesize,
        {
            "planner": "planner",
            "synthesizer": "synthesizer",
        },
    )

    graph.add_edge("synthesizer", END)

    # Persistence — prefer injected checkpointer, fallback to MemorySaver
    if use_persistence:
        if checkpointer is None:
            checkpointer = MemorySaver()
        return graph.compile(checkpointer=checkpointer)

    return graph.compile()


# ═══════════════════════════════════════════════════════════════════════════
#  Convenience Runner
# ═══════════════════════════════════════════════════════════════════════════

def run_research(
    goal: str,
    *,
    max_iterations: int = 3,
    thread_id: str = "default",
    use_persistence: bool = True,
) -> ResearchState:
    """
    Run the full research pipeline synchronously.

    Parameters
    ----------
    goal : str
        The research goal.
    max_iterations : int
        Max Critic → Planner loops before forcing synthesis.
    thread_id : str
        Thread ID for persistence (used with MemorySaver).
    use_persistence : bool
        Whether to enable state checkpointing.

    Returns the final state with the report and all traces.
    """
    app = build_research_graph(use_persistence=use_persistence)

    initial_state: ResearchState = {
        "research_goal": goal,
        "research_plan": {},
        "current_query_index": 0,
        "raw_data_vault": [],
        "visual_analysis": [],
        "screenshots": [],
        "critique_log": [],
        "final_markdown": "",
        "final_report": "",
        "error_log": [],
        "thought_trace": [{
            "agent": "⚡ System",
            "message": f"Research mission started: \"{goal}\"",
            "timestamp": time.time(),
        }],
        "iteration_count": 0,
        "max_iterations": max_iterations,
    }

    config = {"configurable": {"thread_id": thread_id}}
    final_state = app.invoke(initial_state, config=config)
    return final_state


# ═══════════════════════════════════════════════════════════════════════════
#  CLI Quick Test
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    goal = " ".join(sys.argv[1:]) or "What are the latest breakthroughs in nuclear fusion energy in 2026?"
    print(f"\n🚀 Starting research mission: {goal}\n")

    state = run_research(goal, max_iterations=2, use_persistence=False)

    print("\n" + "=" * 70)
    print("THOUGHT TRACE")
    print("=" * 70)
    for entry in state.get("thought_trace", []):
        print(f"  [{entry['agent']}] {entry['message']}")

    print("\n" + "=" * 70)
    print("CRITIQUE LOG")
    print("=" * 70)
    for c in state.get("critique_log", []):
        print(f"  Iteration {c.get('iteration', '?')}: {c.get('overall_score', 0)}/100 → {c.get('verdict', '?')}")

    print("\n" + "=" * 70)
    print("ERROR LOG")
    print("=" * 70)
    for e in state.get("error_log", []):
        print(f"  [{e['error_type']}] {e['url']}: {e['message'][:80]}")

    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)
    print(state.get("final_markdown", "No report generated."))
