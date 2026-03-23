# Automated Web Research Assistant 🔬

A **multi-agent AI research assistant** that searches the web, browses pages, captures screenshots, and writes comprehensive research reports — all automatically.

Built with **LangGraph** for stateful agent orchestration, **Gemini 1.5 Flash** for high-speed analysis, **Claude 3.5 Sonnet** for synthesis, **Tavily AI** for search, and **Playwright** for deep-page browsing.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?logo=streamlit)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-green)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI (app.py)                 │
│              Live Thought Trace • Report View            │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│               LangGraph Orchestrator (agents.py)         │
│                                                          │
│   START → 🗺️ Planner → 🔬 Researcher ⟲ → ✍️ Writer → END │
│                                                          │
│   Planner:    Gemini 1.5 Flash — query decomposition     │
│   Researcher: Gemini 1.5 Flash — extraction & analysis   │
│   Writer:     Claude 3.5 Sonnet — report synthesis       │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│                   Tools Layer (tools.py)                  │
│                                                          │
│   🔍 Tavily Search — LLM-optimized web search            │
│   🌐 Playwright    — headless browser + screenshots      │
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Clone & Install

```bash
# Clone the repo
git clone <repo-url> && cd research-assistant

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers
playwright install chromium
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env and add your API keys
```

| Key | Required | Get it at |
|-----|----------|-----------|
| `GOOGLE_API_KEY` | ✅ Yes | [aistudio.google.com](https://aistudio.google.com/apikey) |
| `TAVILY_API_KEY` | ✅ Yes | [tavily.com](https://tavily.com) |
| `ANTHROPIC_API_KEY` | Optional | [console.anthropic.com](https://console.anthropic.com) |

> If no Anthropic key is set, the Writer falls back to Gemini 1.5 Pro.

### 3. Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Agent Roles

| Agent | Model | Responsibility |
|-------|-------|----------------|
| **🗺️ Planner** | Gemini 1.5 Flash | Decomposes the research goal into 3-5 specific search queries |
| **🔬 Researcher** | Gemini 1.5 Flash + Tavily + Playwright | Searches the web, browses top pages, extracts key findings |
| **✍️ Writer** | Claude 3.5 Sonnet (or Gemini Pro) | Synthesises all notes into a professional, cited Markdown report |

## Features

- **Live Thought Trace** — Watch each agent's reasoning in real time
- **Screenshot Gallery** — Visual captures of analyzed web pages
- **Downloadable Reports** — Export as Markdown with inline citations
- **Fallback Models** — Graceful degradation if Claude key is unavailable
- **Modular Design** — Each component is independently testable

## Project Structure

```
├── app.py              # Streamlit frontend
├── agents.py           # LangGraph multi-agent orchestration
├── tools.py            # Tavily & Playwright tool wrappers
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
└── README.md           # This file
```

## License

MIT
