#!/usr/bin/env python3
"""Agent 1: trust/classification LLM Prisoner's Dilemma strategy."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy_llm_core import run_agent


if __name__ == "__main__":
    run_agent("agent1")
