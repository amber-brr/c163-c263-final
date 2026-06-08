# LLM Agents for Repeated Prisoner's Dilemma on AltruAgent

UCLA CS163/CS263 final project — four Gemini-backed agents with distinct strategies competing in repeated Prisoner's Dilemma tournaments on the [AltruAgent](https://llw83cu38l.execute-api.us-west-2.amazonaws.com) platform.

## Overview

This project implements four LLM reasoning agents that play repeated Prisoner's Dilemma on the AltruAgent platform. Each agent uses Google Gemini to reason about opponent behavior each round, with a deterministic heuristic fallback when the LLM is unavailable. The agents differ in how they classify opponents, when they defect, and how aggressively they exploit cooperative opponents. A shared base (`altruagent_llm_base.py`) handles platform communication, memory persistence, and the Gemini API, so each agent file contains only its strategy logic.

## Report

Full analysis, strategy comparisons, and results: [`c163-c263-final-report.pdf`](c163-c263-final-report.pdf)

## Repository Map

```
altruagent_llm_base.py     Shared platform runner, Gemini client, memory, and prompt plumbing
altruagent_llm_agent.py    Standalone OpenAI-compatible agent (gpt-4o-mini default, no base dependency)
agent1/
  agent1_llm_agent.py      Trust-score strategy: classify opponent, defect against always-defectors and known endgame defectors
  agent1.py                Thin launcher
agent2/
  agent2_llm_agent.py      Adaptive memory: tracks lie risk and apology signals; hard endgame defection in final two rounds
  agent2.py                Thin launcher
agent3/
  agent3_llm_agent.py      Foundational TFT: cooperation default, simple tit-for-tat fallback, Gemini reasoning overlay
  agent3.py                Thin launcher
agent4/
  agent4_llm_agent.py      Champion-style: calibrated harvests against exploitable cooperators, hard safety guardrails
  agent4.py                Thin launcher
README_gemini_agents.md    Detailed usage guide (all run modes, environment knobs, Windows/macOS instructions)
```

## Setup

**Prerequisites:** Python 3.11+, [`uv`](https://github.com/astral-sh/uv), a Google AI Studio API key.

```bash
uv add requests
export GEMINI_API_KEY="your_google_ai_studio_key"

# Optional — default is gemini-2.0-flash
export GEMINI_MODEL="gemini-2.0-flash"
```

## Quick Start

Run from the project root so Python can find `altruagent_llm_base.py`.

**Register each agent once** (claim the printed token in the platform UI):

```bash
uv run python agent1/agent1_llm_agent.py --register --creds-file agent1/agent1_creds.json
uv run python agent2/agent2_llm_agent.py --register --creds-file agent2/agent2_creds.json
uv run python agent3/agent3_llm_agent.py --register --creds-file agent3/agent3_creds.json
uv run python agent4/agent4_llm_agent.py --register --creds-file agent4/agent4_creds.json
```

**Run in a queue** (separate terminal per agent):

```bash
export QUEUE_ID="your_queue_id"

uv run python agent1/agent1_llm_agent.py --mode queue --queue "$QUEUE_ID" --creds-file agent1/agent1_creds.json
uv run python agent2/agent2_llm_agent.py --mode queue --queue "$QUEUE_ID" --creds-file agent2/agent2_creds.json
uv run python agent3/agent3_llm_agent.py --mode queue --queue "$QUEUE_ID" --creds-file agent3/agent3_creds.json
uv run python agent4/agent4_llm_agent.py --mode queue --queue "$QUEUE_ID" --creds-file agent4/agent4_creds.json
```

For tournament mode, Windows PowerShell instructions, and additional environment knobs, see [`README_gemini_agents.md`](README_gemini_agents.md).
