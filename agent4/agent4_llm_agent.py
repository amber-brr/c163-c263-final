#!/usr/bin/env python3
"""Agent 4: champion-style Gemini reasoning agent with hard safety guardrails."""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Tuple

from altruagent_llm_base import COOPERATE, DEFECT, GeminiReasoningAgent, StrategyConfig, run_cli


class Agent4ChampionLLM(GeminiReasoningAgent):
    config = StrategyConfig(
        name="agent4_champion_llm",
        memory_file="agent4_tournament_memory.json",
        guidance=(
            "Champion strategy: build cooperation early, retaliate immediately, forgive quickly when reset is profitable, "
            "and harvest points from opponents who keep cooperating after our defections. Use action-first classification: "
            "deceptive, endgame_exploiter, defector, grim_trigger, retaliatory, exploitable_cooperator, naive_cooperator, "
            "forgiving, alternator, opportunist, balanced. Hard guardrails override the LLM for endgame, high-confidence bad "
            "types, manipulation/trap risk, and recent opponent defection. Use calibrated harvests only when retaliation risk is low."
        ),
        default_message="I prefer stable cooperation, but I respond immediately to exploitation. Cooperate consistently and I will too.",
        endgame_window=int(os.getenv("AGENT4_ENDGAME_WINDOW", "2")),
        memory_histories=8,
    )

    def __init__(self, name, llm):
        super().__init__(name, llm)
        self.exploit_mode = os.getenv("AGENT4_EXPLOIT_MODE", "balanced").lower()

    def classify(self, coop_rate: float, defect_rate: float, recent: List[str], prior: Dict[str, Any]) -> str:
        if self.moves_made < 3 and prior.get("last_known_strategy"):
            return str(prior["last_known_strategy"])
        if defect_rate >= 0.75 and self.moves_made >= 3:
            return "defector"
        if recent.count(DEFECT) >= 2 and coop_rate > 0.55:
            return "endgame_exploiter"
        if coop_rate >= 0.78 and defect_rate <= 0.25 and self.moves_made >= 3:
            return "exploitable_cooperator"
        if coop_rate >= 0.82:
            return "naive_cooperator"
        if coop_rate >= 0.58 and recent.count(COOPERATE) >= 2:
            return "forgiving"
        if 0.35 <= coop_rate <= 0.70 and len(set(recent)) > 1:
            return "alternator"
        if defect_rate >= 0.45 and coop_rate <= 0.60:
            return "opportunist"
        return "balanced" if self.moves_made >= 3 else "unknown"

    def message_signals(self, message: str, defect_rate: float, round_fraction: float) -> Dict[str, float]:
        base = super().message_signals(message, defect_rate, round_fraction)
        msg = message.lower()
        commitment_words = ("tit for tat", "reciprocate", "punish defection", "match your move")
        manip_words = ("trust me", "guarantee", "always cooperate", "promise", "100%")
        base["commitment_score"] = round(min(1.0, sum(w in msg for w in commitment_words) / 2), 2)
        base["manipulation_score"] = round(min(1.0, sum(w in msg for w in manip_words) / 2 + 0.35 * defect_rate), 2)
        return base

    def policy(self, f: Dict[str, Any]) -> Tuple[str, str, bool]:
        label = f["classification"]
        signals = f["message_signals"]
        bad = {"deceptive", "defector", "opportunist", "endgame_exploiter"}
        harvestable = {"naive_cooperator", "exploitable_cooperator", "forgiving"}
        dynamic_endgame = f["is_endgame"] or (f["rounds_left"] <= 2 and label in bad)

        if dynamic_endgame:
            return DEFECT, "hard dynamic endgame guardrail", True
        if label in {"defector", "deceptive", "opportunist"} and f["defect_rate_est"] >= 0.55:
            return DEFECT, "hard bad-type guardrail", True
        if f["recent_defections_est"] >= 2 and (signals["reset_offer_score"] >= 0.30 or signals["apology_score"] >= 0.40):
            if label in {"retaliatory", "forgiving", "balanced", "unknown", "alternator"}:
                return COOPERATE, "repair mutual-defection spiral", False
        if f["last_observed_action"] == DEFECT:
            return DEFECT, "hard retaliation after opponent defected", True
        if signals.get("endgame_trap_risk", 0) >= 0.60 or signals.get("manipulation_score", 0) >= 0.60:
            return DEFECT, "hard trap/manipulation guardrail", True
        if label in harvestable and f["coop_rate_est"] >= 0.70:
            interval = {"safe": 5, "balanced": 4, "aggressive": 3}.get(self.exploit_mode, 4)
            if self.moves_made > 0 and self.moves_made % interval == 0:
                return DEFECT, f"calibrated harvest in {self.exploit_mode} mode", False
        if label in {"grim_trigger", "retaliatory", "alternator"}:
            return COOPERATE, "preserve relationship with retaliatory type", False
        return COOPERATE, "default generous cooperation", False


if __name__ == "__main__":
    sys.exit(run_cli(Agent4ChampionLLM, "Amber-Agent4-Gemini", "Gemini champion-policy repeated-PD agent"))
