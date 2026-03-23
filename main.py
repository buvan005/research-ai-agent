"""
main.py — Standalone CLI runner for the Advanced Multi-Agent Research Pipeline.

Decoupled from any UI. Runs the full research mission autonomously,
prints a live thought trace to stdout, and saves the final report to disk.

Usage:
    python main.py "Your research question here"
    python main.py --max-iterations 3 --output report.md "Research topic"
    python main.py --resume --thread-id my-thread "Continued research"

Features:
    • Live thought trace with timestamps and agent identifiers
    • Automatic report export to Markdown file
    • SQLite-backed persistence via LangGraph SqliteSaver (resumable)
    • Structured error summary + critique audit trail
    • Graceful Ctrl+C handling
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── ANSI Colors for terminal output ──
class C:
    BOLD      = "\033[1m"
    DIM       = "\033[2m"
    RESET     = "\033[0m"
    RED       = "\033[91m"
    GREEN     = "\033[92m"
    YELLOW    = "\033[93m"
    BLUE      = "\033[94m"
    MAGENTA   = "\033[95m"
    CYAN      = "\033[96m"
    WHITE     = "\033[97m"

AGENT_COLORS = {
    "⚡ System":       C.WHITE,
    "🗺️ Planner":     C.CYAN,
    "🔬 Researcher":  C.GREEN,
    "🔍 Critic":      C.YELLOW,
    "✍️ Synthesizer": C.MAGENTA,
}


def print_banner():
    """Print a startup banner."""
    print(f"""
{C.BOLD}{C.CYAN}╔══════════════════════════════════════════════════════════════╗
║      🔬  Advanced Multi-Agent Research Assistant  🔬        ║
║                                                              ║
║   Planner → Researcher → Critic → Synthesizer               ║
║   Self-correcting loop · Vision extraction · Persistent      ║
╚══════════════════════════════════════════════════════════════╝{C.RESET}
""")


def print_trace_entry(entry: dict):
    """Pretty-print a single thought trace entry."""
    agent = entry.get("agent", "Unknown")
    message = entry.get("message", "")
    ts = entry.get("timestamp", 0)
    time_str = datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts else "??:??:??"
    color = AGENT_COLORS.get(agent, C.WHITE)

    print(f"  {C.DIM}{time_str}{C.RESET}  {color}{agent}{C.RESET}  {message}")


def print_critique_summary(critique_log: list[dict]):
    """Print a formatted critique audit trail."""
    print(f"\n{C.BOLD}{'═' * 70}")
    print(f"  QUALITY AUDIT TRAIL")
    print(f"{'═' * 70}{C.RESET}")

    for c in critique_log:
        iteration = c.get("iteration", "?")
        overall = c.get("overall_score", 0)
        verdict = c.get("verdict", "?")
        recency = c.get("recency_score", 0)
        diversity = c.get("diversity_score", 0)
        completeness = c.get("completeness_score", 0)

        v_color = C.GREEN if verdict == "pass" else C.RED
        v_emoji = "✅" if verdict == "pass" else "❌"

        print(f"\n  {C.BOLD}Iteration {iteration}:{C.RESET}")
        print(f"    Overall:      {v_color}{overall}/100 {v_emoji}{C.RESET}")
        print(f"    Recency:      {recency}/100")
        print(f"    Diversity:    {diversity}/100")
        print(f"    Completeness: {completeness}/100")

        issues = c.get("issues", [])
        if issues:
            print(f"    {C.YELLOW}Issues:{C.RESET}")
            for issue in issues[:5]:
                print(f"      • {issue}")

        gaps = c.get("gaps", [])
        if gaps:
            print(f"    {C.CYAN}Gaps:{C.RESET}")
            for gap in gaps[:5]:
                print(f"      • {gap}")


def print_error_summary(error_log: list[dict]):
    """Print a formatted error summary."""
    if not error_log:
        print(f"\n  {C.GREEN}No errors encountered during research.{C.RESET}")
        return

    print(f"\n{C.BOLD}{'═' * 70}")
    print(f"  ERROR LOG ({len(error_log)} errors)")
    print(f"{'═' * 70}{C.RESET}")

    for e in error_log:
        etype = e.get("error_type", "UNKNOWN")
        url = e.get("url", "N/A")
        msg = e.get("message", "")[:80]
        color = {
            "CAPTCHA": C.YELLOW,
            "HTTP_ERROR": C.RED,
            "TIMEOUT": C.YELLOW,
            "SEARCH_ERROR": C.RED,
            "EXCEPTION": C.RED,
        }.get(etype, C.WHITE)

        print(f"  {color}[{etype}]{C.RESET}  {url[:60]}")
        print(f"           {C.DIM}{msg}{C.RESET}")


def print_stats(state: dict, elapsed: float):
    """Print a mission statistics summary."""
    vault = state.get("raw_data_vault", [])
    visual = state.get("visual_analysis", [])
    screenshots = state.get("screenshots", [])
    errors = state.get("error_log", [])
    critiques = state.get("critique_log", [])
    plan = state.get("research_plan", {})
    queries = plan.get("queries", []) + plan.get("gap_queries", [])
    domains = set(e.get("domain", "") for e in vault)

    print(f"\n{C.BOLD}{'═' * 70}")
    print(f"  MISSION STATISTICS")
    print(f"{'═' * 70}{C.RESET}")
    print(f"  Duration:         {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Queries executed: {len(queries)}")
    print(f"  Vault entries:    {len(vault)}")
    print(f"  Unique domains:   {len(domains)} — {', '.join(sorted(domains)[:8])}")
    print(f"  Visual extracts:  {len(visual)}")
    print(f"  Screenshots:      {len(screenshots)}")
    print(f"  Critic iterations:{len(critiques)}")
    print(f"  Errors handled:   {len(errors)}")

    report = state.get("final_markdown", "")
    if report:
        print(f"  Report length:    {len(report)} chars, {len(report.splitlines())} lines")


def save_report(report: str, output_path: str, state: dict):
    """Save the final report to a Markdown file with metadata header."""
    goal = state.get("research_goal", "Unknown")
    critiques = state.get("critique_log", [])
    final_score = critiques[-1].get("overall_score", "N/A") if critiques else "N/A"
    iterations = state.get("iteration_count", 0)

    metadata_header = (
        f"<!-- \n"
        f"  Research Assistant Report\n"
        f"  Goal: {goal}\n"
        f"  Generated: {datetime.now().isoformat()}\n"
        f"  Quality Score: {final_score}/100\n"
        f"  Critic Iterations: {iterations}\n"
        f"  Vault Entries: {len(state.get('raw_data_vault', []))}\n"
        f"-->\n\n"
    )

    Path(output_path).write_text(metadata_header + report, encoding="utf-8")
    print(f"\n  {C.GREEN}✅ Report saved to: {output_path}{C.RESET}")


def validate_env():
    """Check that required API keys are present."""
    missing = []
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")

    if missing:
        print(f"\n  {C.RED}❌ Missing required API keys: {', '.join(missing)}{C.RESET}")
        print(f"  {C.DIM}Set them in a .env file or as environment variables.{C.RESET}")
        sys.exit(1)

    if not os.getenv("ANTHROPIC_API_KEY"):
        print(f"  {C.YELLOW}⚠️  No ANTHROPIC_API_KEY — Synthesizer will use Gemini Pro fallback{C.RESET}")


def _get_sqlite_checkpointer(db_path: str):
    """
    Create a SqliteSaver checkpointer for on-disk persistence.

    Falls back to MemorySaver if langgraph-checkpoint-sqlite is not installed.
    """
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3

        conn = sqlite3.connect(db_path, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()       # create tables if they don't exist
        return saver
    except ImportError:
        print(f"  {C.YELLOW}⚠️  langgraph-checkpoint-sqlite not installed "
              f"— falling back to in-memory MemorySaver{C.RESET}")
        print(f"  {C.DIM}pip install langgraph-checkpoint-sqlite aiosqlite{C.RESET}")
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Multi-Agent Research Assistant — CLI Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "Latest breakthroughs in nuclear fusion 2026"
  python main.py --max-iterations 2 --output fusion.md "Fusion energy progress"
  python main.py --no-persist "Quick research topic"
        """,
    )
    parser.add_argument(
        "goal",
        type=str,
        help="The research goal or question to investigate.",
    )
    parser.add_argument(
        "--max-iterations", "-m",
        type=int,
        default=3,
        help="Maximum Critic → Planner correction loops (default: 3).",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path for the report (default: research_report_<timestamp>.md).",
    )
    parser.add_argument(
        "--thread-id", "-t",
        type=str,
        default="default",
        help="Thread ID for persistence (allows resuming missions).",
    )
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Disable SQLite persistence (stateless run).",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="research_checkpoints.db",
        help="Path to SQLite database for checkpointing (default: research_checkpoints.db).",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress live thought trace (only show final report).",
    )

    args = parser.parse_args()

    # ── Setup ──
    print_banner()
    validate_env()

    goal = args.goal
    use_persistence = not args.no_persist

    print(f"\n  {C.BOLD}Research Goal:{C.RESET} {goal}")
    print(f"  {C.BOLD}Max Iterations:{C.RESET} {args.max_iterations}")
    print(f"  {C.BOLD}Persistence:{C.RESET} {'✅ SQLite → ' + args.db_path if use_persistence else '❌ Disabled'}")
    print(f"  {C.BOLD}Thread ID:{C.RESET} {args.thread_id}")
    print()

    # ── Graceful Ctrl+C ──
    interrupted = False

    def signal_handler(sig, frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            print(f"\n\n  {C.YELLOW}⚠️  Ctrl+C received — finishing current step...{C.RESET}")
        else:
            print(f"\n  {C.RED}Force exit.{C.RESET}")
            sys.exit(1)

    signal.signal(signal.SIGINT, signal_handler)

    # ── Import agents (heavy imports happen here) ──
    print(f"  {C.DIM}Loading agent framework...{C.RESET}")
    from agents import build_research_graph

    # ── Build the graph with the appropriate checkpointer ──
    checkpointer = None
    if use_persistence:
        checkpointer = _get_sqlite_checkpointer(args.db_path)

    app = build_research_graph(
        use_persistence=use_persistence,
        checkpointer=checkpointer,
    )

    # ── Prepare initial state ──
    initial_state = {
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
            "message": f'Research mission started: "{goal}"',
            "timestamp": time.time(),
        }],
        "iteration_count": 0,
        "max_iterations": args.max_iterations,
    }

    config = {"configurable": {"thread_id": args.thread_id}}

    # ── Execute research ──
    print(f"\n{C.BOLD}{'─' * 70}")
    print(f"  LIVE THOUGHT TRACE")
    print(f"{'─' * 70}{C.RESET}\n")

    t0 = time.time()

    state = app.invoke(initial_state, config=config)

    elapsed = time.time() - t0

    # ── Print thought trace ──
    if not args.quiet:
        for entry in state.get("thought_trace", []):
            print_trace_entry(entry)

    # ── Summaries ──
    print_critique_summary(state.get("critique_log", []))
    print_error_summary(state.get("error_log", []))
    print_stats(state, elapsed)

    # ── Final Report ──
    report = state.get("final_markdown", "")
    if report:
        print(f"\n{C.BOLD}{'═' * 70}")
        print(f"  FINAL RESEARCH REPORT")
        print(f"{'═' * 70}{C.RESET}\n")
        print(report)

        # ── Save to file ──
        if args.output:
            output_path = args.output
        else:
            ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"research_report_{ts_slug}.md"

        save_report(report, output_path, state)
    else:
        print(f"\n  {C.RED}❌ No report was generated.{C.RESET}")

    print(f"\n  {C.DIM}Mission complete.{C.RESET}\n")


if __name__ == "__main__":
    main()
