"""
tools.py — Enhanced tool layer for the multi-agent research pipeline.

Tools:
  • tavily_search   — LLM-optimized web search via Tavily AI
  • browse_page     — SPA-aware deep-page nav + network-idle + screenshots
  • vision_extract  — Gemini 1.5 Flash vision extraction from screenshots
  • detect_captcha  — Heuristic CAPTCHA / bot-wall detection on page content

Designed for robustness: every public function returns data or a structured
error dict—it never raises into the calling graph.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import time
import textwrap
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from markdownify import markdownify as md
from tavily import TavilyClient

# ---------------------------------------------------------------------------
#  Tavily Search Tool
# ---------------------------------------------------------------------------

_tavily: Optional[TavilyClient] = None


def _get_tavily_client() -> TavilyClient:
    """Lazily initialise the Tavily client."""
    global _tavily
    if _tavily is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "TAVILY_API_KEY is not set. "
                "Please add it to your .env file."
            )
        _tavily = TavilyClient(api_key=api_key)
    return _tavily


def tavily_search(
    query: str,
    *,
    max_results: int = 5,
    search_depth: str = "advanced",
    include_answer: bool = True,
) -> dict:
    """
    Run an LLM-optimized web search via Tavily AI.

    Returns dict with keys: answer, results[], error (optional).
    Never raises — wraps all failures into the error field.
    """
    client = _get_tavily_client()
    try:
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_answer=include_answer,
        )
    except Exception as exc:
        return {
            "answer": None,
            "results": [],
            "error": f"Tavily search failed: {exc}",
        }

    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
            "score": r.get("score", 0.0),
        }
        for r in response.get("results", [])
    ]

    return {
        "answer": response.get("answer"),
        "results": results,
    }


# ---------------------------------------------------------------------------
#  CAPTCHA / Bot-Wall Detection
# ---------------------------------------------------------------------------

_CAPTCHA_SIGNALS = [
    "captcha", "recaptcha", "hcaptcha", "cf-challenge", "challenge-platform",
    "are you a robot", "are you human", "verify you are human",
    "access denied", "blocked", "cloudflare", "just a moment",
    "enable javascript", "please turn javascript on",
    "checking your browser", "security check",
]


def detect_captcha(html_text: str) -> dict:
    """
    Heuristic check for CAPTCHA / bot-wall content in raw HTML or text.

    Returns dict:
        detected: bool
        signals:  list[str] — which patterns matched
    """
    lower = html_text.lower()
    found = [sig for sig in _CAPTCHA_SIGNALS if sig in lower]
    # Cloudflare challenge pages are typically very short
    short_page = len(html_text.strip()) < 2000
    is_captcha = len(found) >= 2 or (len(found) >= 1 and short_page)
    return {"detected": is_captcha, "signals": found}


# ---------------------------------------------------------------------------
#  Playwright Browser Tool — SPA-Aware, Network-Idle, Stealth-Enhanced
#  Patterns from @go-playwright: UA rotation, viewport jitter, singleton
#  browser, per-context isolation, explicit timeouts, idle behavior.
# ---------------------------------------------------------------------------

# Rotating user-agent pool to avoid fingerprinting (stealth pattern)
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
]


def _random_viewport() -> dict:
    """Viewport randomization (±20px jitter) to avoid fingerprinting."""
    return {
        "width": 1360 + random.randint(-20, 20),
        "height": 900 + random.randint(-20, 20),
    }


@dataclass
class PageData:
    """Extracted data from a single web page."""
    url: str
    title: str = ""
    text_content: str = ""
    raw_html: str = ""
    screenshot_b64: str = ""
    error: str = ""
    status_code: int = 0
    captcha_detected: bool = False
    captcha_signals: list = field(default_factory=list)
    load_time_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "title": self.title,
            "text_content": self.text_content[:12_000],  # generous trim
            "has_screenshot": bool(self.screenshot_b64),
            "error": self.error,
            "status_code": self.status_code,
            "captcha_detected": self.captcha_detected,
            "load_time_ms": round(self.load_time_ms, 1),
        }


def _clean_text(html: str) -> str:
    """Convert raw HTML to readable Markdown, stripping boilerplate."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                     "noscript", "iframe", "svg", "form"]):
        tag.decompose()
    raw_md = md(str(soup), heading_style="ATX", strip=["img"])
    cleaned = re.sub(r"\n{3,}", "\n\n", raw_md)
    return cleaned.strip()


async def _browse_async(
    url: str,
    *,
    timeout_ms: int = 35_000,
    take_screenshot: bool = True,
    wait_for_network_idle: bool = True,
) -> PageData:
    """
    Internal async Playwright implementation with stealth patterns.

    SPA handling:
      1. Navigate with domcontentloaded (fast first paint).
      2. Wait for networkidle to catch XHR/fetch calls.
      3. Random settle delay (behavioural noise) for late JS renders.

    Stealth (@go-playwright patterns):
      • Rotated user-agent per context
      • Randomised viewport (±20px jitter)
      • Explicit per-operation timeouts (never use defaults)
      • Single browser, per-URL context (lightweight isolation)
    """
    from playwright.async_api import async_playwright

    page_data = PageData(url=url)
    pw = None
    browser = None
    t0 = time.monotonic()

    try:
        pw = await async_playwright().start()
        browser = await pw.chromium.launch(headless=True)

        # --- Stealth: rotate UA + randomise viewport per context ---
        context = await browser.new_context(
            viewport=_random_viewport(),
            user_agent=random.choice(_USER_AGENTS),
            ignore_https_errors=True,
            java_script_enabled=True,
        )

        page = await context.new_page()

        # --- Navigate with explicit timeout ---
        response = await page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=timeout_ms,
        )
        if response:
            page_data.status_code = response.status

        # --- Wait for network idle (SPA data loads) ---
        if wait_for_network_idle:
            try:
                await page.wait_for_load_state(
                    "networkidle", timeout=min(12_000, timeout_ms)
                )
            except Exception:
                pass  # timeout is acceptable — page may still stream

        # --- Behavioural noise: random settle delay (1.0–2.5s) ---
        settle_ms = random.randint(1000, 2500)
        await page.wait_for_timeout(settle_ms)

        # --- Random scroll to mimic human reading pattern ---
        try:
            await page.evaluate(
                "window.scrollBy(0, Math.floor(Math.random() * 400 + 100))"
            )
            await page.wait_for_timeout(random.randint(300, 700))
        except Exception:
            pass  # non-critical

        page_data.title = await page.title()
        html = await page.content()
        page_data.raw_html = html
        page_data.text_content = _clean_text(html)
        page_data.load_time_ms = (time.monotonic() - t0) * 1000

        # --- CAPTCHA / bot-wall detection ---
        captcha_result = detect_captcha(html)
        page_data.captcha_detected = captcha_result["detected"]
        page_data.captcha_signals = captcha_result["signals"]

        # --- HTTP error detection ---
        if page_data.status_code >= 400:
            page_data.error = f"HTTP {page_data.status_code}"

        # --- Screenshot (scroll back to top first) ---
        if take_screenshot and not page_data.captcha_detected:
            try:
                await page.evaluate("window.scrollTo(0, 0)")
                await page.wait_for_timeout(200)
            except Exception:
                pass
            screenshot_bytes = await page.screenshot(full_page=False)
            page_data.screenshot_b64 = base64.b64encode(screenshot_bytes).decode()

    except Exception as exc:
        page_data.error = str(exc)[:500]
        page_data.load_time_ms = (time.monotonic() - t0) * 1000
    finally:
        if browser:
            await browser.close()
        if pw:
            await pw.stop()

    return page_data


def browse_page(
    url: str,
    *,
    take_screenshot: bool = True,
    timeout_ms: int = 35_000,
    wait_for_network_idle: bool = True,
) -> tuple[dict, str]:
    """
    Navigate to a URL with headless Chromium, extract text, capture screenshot.

    Returns (page_dict, screenshot_b64).
    Error-safe: never raises into the calling graph.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                page_data = pool.submit(
                    asyncio.run,
                    _browse_async(
                        url,
                        take_screenshot=take_screenshot,
                        timeout_ms=timeout_ms,
                        wait_for_network_idle=wait_for_network_idle,
                    ),
                ).result()
        else:
            page_data = loop.run_until_complete(
                _browse_async(
                    url,
                    take_screenshot=take_screenshot,
                    timeout_ms=timeout_ms,
                    wait_for_network_idle=wait_for_network_idle,
                )
            )
    except RuntimeError:
        page_data = asyncio.run(
            _browse_async(
                url,
                take_screenshot=take_screenshot,
                timeout_ms=timeout_ms,
                wait_for_network_idle=wait_for_network_idle,
            )
        )

    return page_data.to_dict(), page_data.screenshot_b64


# ---------------------------------------------------------------------------
#  Gemini Vision Extraction
# ---------------------------------------------------------------------------

def vision_extract(
    screenshot_b64: str,
    extraction_prompt: str,
    *,
    source_url: str = "",
) -> dict:
    """
    Use Gemini 1.5 Flash to extract structured data from a screenshot.

    For charts, pricing tables, infographics — anything visual that text
    extraction misses.

    Parameters
    ----------
    screenshot_b64 : str
        Base64-encoded PNG screenshot.
    extraction_prompt : str
        What to extract (e.g. "Extract all pricing tiers as JSON").
    source_url : str
        The URL the screenshot was taken from (for provenance).

    Returns
    -------
    dict with keys:
        extracted_data : str  — the model's extraction (JSON or text)
        source_url     : str
        error          : str  — empty string if no error
    """
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage

    result = {"extracted_data": "", "source_url": source_url, "error": ""}

    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.1,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )

        message = HumanMessage(
            content=[
                {"type": "text", "text": extraction_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{screenshot_b64}",
                    },
                },
            ]
        )

        response = llm.invoke([message])
        result["extracted_data"] = response.content.strip()

    except Exception as exc:
        result["error"] = f"Vision extraction failed: {str(exc)[:300]}"

    return result


# ---------------------------------------------------------------------------
#  URL Authority Heuristic
# ---------------------------------------------------------------------------

_HIGH_AUTHORITY_DOMAINS = {
    "nature.com", "science.org", "arxiv.org", "ieee.org", "acm.org",
    "reuters.com", "bbc.com", "nytimes.com", "washingtonpost.com",
    "theguardian.com", "techcrunch.com", "arstechnica.com", "wired.com",
    "github.com", "stackoverflow.com", "wikipedia.org",
    "gov", "edu", "who.int", "nih.gov", "cdc.gov",
}


def score_url_authority(url: str) -> float:
    """
    Return a 0.0–1.0 authority score for a URL based on domain heuristics.
    Not a replacement for real PageRank but useful for prioritisation.
    """
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().replace("www.", "")
        tld = domain.split(".")[-1] if "." in domain else ""

        # Exact match on known-good domains
        for auth in _HIGH_AUTHORITY_DOMAINS:
            if auth in domain:
                return 0.95

        # TLD-based scoring
        if tld in ("gov", "edu", "mil"):
            return 0.9
        if tld in ("org", "int"):
            return 0.7

        # Default
        return 0.5

    except Exception:
        return 0.3


# ---------------------------------------------------------------------------
#  Quick Smoke Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    print("=== Tavily Search Test ===")
    res = tavily_search("latest advances in quantum computing 2026")
    print(f"Answer: {res['answer'][:200] if res.get('answer') else 'N/A'}")
    print(f"Results: {len(res['results'])} found\n")

    print("=== Playwright Browse Test (SPA-aware) ===")
    data, ss = browse_page("https://en.wikipedia.org/wiki/Python_(programming_language)")
    print(f"Title      : {data['title']}")
    print(f"Text len   : {len(data['text_content'])} chars")
    print(f"Screenshot : {data['has_screenshot']}")
    print(f"CAPTCHA    : {data['captcha_detected']}")
    print(f"Load time  : {data['load_time_ms']}ms")
    print(f"Status     : {data['status_code']}")

    if ss:
        print("\n=== Vision Extraction Test ===")
        vr = vision_extract(
            ss,
            "Describe what you see in this screenshot in 2-3 sentences.",
            source_url=data["url"],
        )
        print(f"Extracted: {vr['extracted_data'][:300]}")
        print(f"Error: {vr['error'] or 'None'}")
