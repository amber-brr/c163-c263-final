#!/usr/bin/env python3
"""Agent 1: trust-weighted Gemini reasoning agent for AltruAgent repeated PD."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

from altruagent_llm_base import COOPERATE, DEFECT, GeminiReasoningAgent, StrategyConfig, run_cli


class Agent1TrustLLM(GeminiReasoningAgent):
    config = StrategyConfig(
        name="agent1_trust_llm",
        memory_file="agent1_tournament_memory.json",
        guidance=(
            "V1 strategy: estimate trust from actions; treat defection as more costly than cooperation is helpful. "
            "Classify opponents as mostly_cooperative, always_defect, shifting, tit_for_tat_or_mixed, or endgame_defector. "
            "Prefer sustained +2/+2 cooperation with reliable cooperators, defect against always-defectors, and preempt known "
            "endgame defectors late. Final-round defection is rational, but use reasoning if cooperation may preserve future matches."
        ),
        default_message="I will start cooperatively and keep cooperating while it is reciprocated. Repeated defection will be punished.",
        endgame_window=2,
        memory_histories=5,
    )

    def classify(self, coop_rate: float, defect_rate: float, recent: List[str], prior: Dict[str, Any]) -> str:
        if self.moves_made < 3 and prior.get("last_known_strategy"):
            return str(prior["last_known_strategy"])
        recent_coop = recent.count(COOPERATE) / max(1, len(recent))
        if self.moves_made >= 3 and coop_rate > 0.60 and recent_coop < 0.34:
            return "endgame_defector"
        if coop_rate >= 0.80:
            return "mostly_cooperative"
        if coop_rate <= 0.30 and self.moves_made >= 2:
            return "always_defect"
        if abs(recent_coop - coop_rate) > 0.30 and self.moves_made >= 3:
            return "shifting"
        if 0.40 <= coop_rate <= 0.60:
            return "tit_for_tat_or_mixed"
        return "mixed"

    def policy(self, f: Dict[str, Any]) -> Tuple[str, str, bool]:
        prior = f.get("prior_memory") or {}
        label = f["classification"]
        if f["round_num"] >= f["total_rounds"]:
            return DEFECT, "fallback: final round has no retaliation risk", False
        if f["is_endgame"] and (label == "endgame_defector" or prior.get("is_endgame_defector")):
            return DEFECT, "known or detected endgame defector", False
        if label == "always_defect":
            return DEFECT, "mutual defection beats being exploited", False
        if self.moves_made == 0:
            return COOPERATE, "cooperative opening to build +2/+2 path", False
        if f["last_observed_action"] == DEFECT:
            return DEFECT, "tit-for-tat response to recent defection", False
        return COOPERATE, "trust and history favor mutual cooperation", False


if __name__ == "__main__":
    sys.exit(run_cli(Agent1TrustLLM, "Amber-Agent1-Gemini", "Gemini LLM trust-score repeated-PD agent"))
