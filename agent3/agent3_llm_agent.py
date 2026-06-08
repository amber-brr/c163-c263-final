#!/usr/bin/env python3
"""Agent 3: foundational Gemini reasoning agent with simple TFT fallback."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

from altruagent_llm_base import COOPERATE, DEFECT, GeminiReasoningAgent, StrategyConfig, run_cli


class Agent3FoundationalLLM(GeminiReasoningAgent):
    config = StrategyConfig(
        name="agent3_foundational_llm",
        memory_file="agent3_tournament_memory.json",
        guidance=(
            "Foundational strategy: cooperation is the default because repeated +2/+2 beats mutual defection. "
            "Use a trust score, simple opponent classification, LLM reasoning, tit-for-tat fallback, and persistent memory. "
            "Punish always-defectors, mirror mixed opponents, remain aware of endgame incentives, and optimize average payoff. "
            "Messages are strategic signals; do not trust them over observed actions."
        ),
        default_message="I will begin cooperatively. I reward cooperation, mirror defection, and can forgive when cooperation returns.",
        endgame_window=2,
        memory_histories=5,
    )

    def classify(self, coop_rate: float, defect_rate: float, recent: List[str], prior: Dict[str, Any]) -> str:
        if self.moves_made < 3 and prior.get("last_known_strategy"):
            return str(prior["last_known_strategy"])
        if self.moves_made >= 3 and coop_rate > 0.60 and recent.count(COOPERATE) / max(1, len(recent)) < 0.34:
            return "endgame_defector"
        if coop_rate >= 0.80:
            return "mostly_cooperative"
        if coop_rate <= 0.30 and self.moves_made >= 2:
            return "always_defect"
        if 0.40 <= coop_rate <= 0.60:
            return "tit_for_tat_or_mixed"
        return "mixed"

    def policy(self, f: Dict[str, Any]) -> Tuple[str, str, bool]:
        if f["round_num"] >= f["total_rounds"]:
            return DEFECT, "fallback final-round defection", False
        if f["classification"] == "always_defect":
            return DEFECT, "fallback against always-defect", False
        if self.moves_made == 0:
            return COOPERATE, "cooperative default opener", False
        if f["last_observed_action"] in {COOPERATE, DEFECT}:
            return f["last_observed_action"], "simple tit-for-tat fallback", False
        return COOPERATE, "no clear bad evidence", False


if __name__ == "__main__":
    sys.exit(run_cli(Agent3FoundationalLLM, "Amber-Agent3-Gemini", "Gemini foundational repeated-PD agent"))
