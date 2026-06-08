#!/usr/bin/env python3
"""Agent 2: adaptive-memory Gemini reasoning agent with hard endgame defection."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

from altruagent_llm_base import COOPERATE, DEFECT, GeminiReasoningAgent, StrategyConfig, run_cli


class Agent2AdaptiveLLM(GeminiReasoningAgent):
    config = StrategyConfig(
        name="agent2_adaptive_llm",
        memory_file="agent2_tournament_memory.json",
        guidance=(
            "V2 strategy: action history beats cheap talk. Track lie risk, retaliation, forgiveness, recent defections, "
            "mutual-defection spirals, apology/reset offers, bait-and-switch risk, and endgame-trap risk. "
            "Hard rule: defect in the final two rounds to avoid unnecessary LLM calls. Outside endgame, punish defections, "
            "clear punishment when the opponent cooperates, and cooperate for credible contrition resets with redeemable opponents."
        ),
        default_message="I will cooperate if you reciprocate. If either of us defects, I am open to a quick reset after cooperation returns.",
        endgame_window=2,
        memory_histories=5,
    )

    def classify(self, coop_rate: float, defect_rate: float, recent: List[str], prior: Dict[str, Any]) -> str:
        if self.moves_made < 3 and prior.get("last_known_strategy"):
            return str(prior["last_known_strategy"])
        if defect_rate >= 0.65 and self.moves_made >= 3:
            return "defector"
        if recent.count(DEFECT) >= 2 and coop_rate > 0.55:
            return "endgame_exploiter"
        if coop_rate >= 0.80 and defect_rate <= 0.25:
            return "naive_cooperator"
        if coop_rate >= 0.55 and recent.count(COOPERATE) >= 2:
            return "forgiving"
        if 0.35 <= coop_rate <= 0.70:
            return "balanced"
        return "unknown"

    def policy(self, f: Dict[str, Any]) -> Tuple[str, str, bool]:
        label = f["classification"]
        signals = f["message_signals"]
        if f["is_endgame"]:
            return DEFECT, "hard endgame rule: final two rounds defect", True
        if f["recent_defections_est"] >= 2 and (signals["reset_offer_score"] >= 0.30 or signals["apology_score"] >= 0.40):
            if label in {"retaliatory", "forgiving", "balanced", "unknown"}:
                return COOPERATE, "contrition reset may restore +2/+2", False
        if f["last_observed_action"] == DEFECT:
            if label in {"defector", "deceptive", "endgame_exploiter"}:
                return DEFECT, "two-round punishment for unsafe type", False
            return DEFECT, "one-round punishment for last defection", False
        if signals["endgame_trap_risk"] >= 0.65:
            return DEFECT, "high endgame trap risk", False
        if label in {"defector", "deceptive"} and f["defect_rate_est"] >= 0.50:
            return DEFECT, "action history indicates unsafe opponent", False
        return COOPERATE, "non-endgame default: cooperate unless exploited", False


if __name__ == "__main__":
    sys.exit(run_cli(Agent2AdaptiveLLM, "Amber-Agent2-Gemini", "Gemini adaptive-memory repeated-PD agent"))
