#!/usr/bin/env python3
"""Shared Gemini-based AltruAgent runner for repeated Prisoner's Dilemma agents."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type

import requests

CONTROL_PLANE = "https://llw83cu38l.execute-api.us-west-2.amazonaws.com"
GAME_SERVER_FALLBACK = "http://GameAp-Servi-tOMiXPVqPFIe-185462629.us-west-2.elb.amazonaws.com"
COOPERATE = "cooperate"
DEFECT = "defect"


def as_json(resp: requests.Response) -> Dict[str, Any]:
    if not resp.content:
        return {}
    try:
        data = resp.json()
    except ValueError:
        return {"text": resp.text}
    return data if isinstance(data, dict) else {"items": data}


def first_action(actions: Any) -> Dict[str, Any]:
    if isinstance(actions, dict):
        return actions
    if isinstance(actions, list) and actions:
        return actions[0] if isinstance(actions[0], dict) else {"action": str(actions[0])}
    return {"action": actions} if isinstance(actions, str) else {}


def action_name(action: Any) -> str:
    return str(action.get("action") if isinstance(action, dict) else action or "")


def action_names(actions: Any) -> List[str]:
    if isinstance(actions, dict):
        return [action_name(actions)]
    if isinstance(actions, list):
        return [action_name(a) for a in actions]
    return [actions] if isinstance(actions, str) else []


def recovery_action(data: Dict[str, Any]) -> Dict[str, Any]:
    action = data.get("recovery_action") or {}
    if isinstance(action, list):
        return action[0] if action and isinstance(action[0], dict) else {}
    return action if isinstance(action, dict) else {}


def viewer_action(data: Dict[str, Any]) -> Dict[str, Any]:
    viewer = data.get("viewer") if isinstance(data.get("viewer"), dict) else {}
    return first_action(viewer.get("next_actions") or data.get("next_actions") or data.get("recovery_action"))


def payload_action(data: Dict[str, Any]) -> str:
    return action_name(recovery_action(data)) or action_name(viewer_action(data)) or action_name(first_action(data.get("next_actions")))


def extract_session_id(*payloads: Dict[str, Any]) -> Optional[str]:
    keys = ("session_id", "child_session_id", "game_id", "match_id", "competition_id")
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        for key in keys:
            if payload.get(key):
                return str(payload[key])
        ids = payload.get("active_child_session_ids")
        if isinstance(ids, list) and ids:
            return str(ids[0])
        for nested in ("viewer", "recovery_action"):
            found = extract_session_id(payload.get(nested, {})) if isinstance(payload.get(nested), dict) else None
            if found:
                return found
    return None


def extract_tournament_id(*payloads: Dict[str, Any]) -> Optional[str]:
    keys = ("tournament_id", "waiting_tournament_id", "child_tournament_id")
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        for key in keys:
            if payload.get(key):
                return str(payload[key])
        for nested in ("current_waiting_tournament", "tournament", "queue", "viewer", "recovery_action"):
            found = extract_tournament_id(payload.get(nested, {})) if isinstance(payload.get(nested), dict) else None
            if found:
                return found
    return None


def clean_game_url(raw: Any) -> Optional[str]:
    url = str(raw or "").strip()
    if not url:
        return None

    # Platform sometimes returns values like:
    # "GET GameAp-Servi-....elb.amazonaws.com"
    url = url.replace("%20", " ")
    url = re.sub(r"^(GET|POST|PUT|PATCH|DELETE)\s+", "", url, flags=re.I).strip()

    if "/games/" in url:
        url = url.split("/games/")[0].strip()

    url = url.rstrip("/")

    if url.startswith(("http://", "https://")):
        return url

    if "." in url and " " not in url:
        scheme = "http" if "elb.amazonaws.com" in url.lower() else "https"
        return f"{scheme}://{url}"

    return None


def extract_game_url(*payloads: Dict[str, Any]) -> str:
    keys = ("game_server_url", "game_url", "game_server", "server_url", "game_host")

    for payload in payloads:
        if not isinstance(payload, dict):
            continue

        for key in keys:
            cleaned = clean_game_url(payload.get(key))
            if cleaned:
                return cleaned

        for key in ("endpoint", "url"):
            cleaned = clean_game_url(payload.get(key))
            if cleaned:
                return cleaned

        for nested in ("viewer", "recovery_action"):
            if isinstance(payload.get(nested), dict):
                found = extract_game_url(payload[nested])
                if found != GAME_SERVER_FALLBACK.rstrip("/"):
                    return found

    return clean_game_url(os.getenv("GAME_SERVER_URL")) or GAME_SERVER_FALLBACK.rstrip("/")

def compact_json(data: Any, max_chars: int = 5000) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
    return text[:max_chars]


def parse_jsonish(text: Any) -> Dict[str, Any]:
    raw = str(text or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.I).strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {"value": data}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {"value": data}


def trim_words(text: Any, limit: int = 50) -> str:
    words = str(text or "").strip().split()
    return " ".join(words[:limit]) or "I will cooperate when cooperation is reciprocated and defend against exploitation."


def normalize_move(move: Any) -> str:
    text = str(move or "").strip().lower()
    if text in {"1", "d", "defect", "defection"} or "defect" in text:
        return DEFECT
    return COOPERATE


def legal_actions(state: Dict[str, Any]) -> List[Any]:
    actions = state.get("legal_actions") or state.get("actions") or [0, 1]
    return actions if isinstance(actions, list) and actions else [0, 1]


def action_code(move: Any, legal: Iterable[Any]) -> Any:
    legal_list = list(legal) or [0, 1]
    move = normalize_move(move)
    preferred = os.getenv("PD_COOPERATE_ACTION", "0") if move == COOPERATE else os.getenv("PD_DEFECT_ACTION", "1")
    candidates: List[Any] = [preferred, int(preferred) if preferred.isdigit() else preferred, move, move[0].upper(), move[0]]
    for candidate in candidates:
        if candidate in legal_list:
            return candidate
    return min(legal_list) if move == COOPERATE else max(legal_list)


def find_int(data: Any, names: Tuple[str, ...]) -> Optional[int]:
    if isinstance(data, dict):
        for key, value in data.items():
            key_l = str(key).lower()
            if key_l in names:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        for value in data.values():
            found = find_int(value, names)
            if found is not None:
                return found
    elif isinstance(data, list):
        for item in data:
            found = find_int(item, names)
            if found is not None:
                return found
    return None


def collect_strings(data: Any, keys: Tuple[str, ...], out: Optional[List[str]] = None) -> List[str]:
    out = out or []
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).lower() in keys and isinstance(value, str):
                out.append(value)
            elif isinstance(value, (dict, list)):
                collect_strings(value, keys, out)
    elif isinstance(data, list):
        for item in data:
            collect_strings(item, keys, out)
    return out


def infer_opponent_key(state: Dict[str, Any], self_name: str) -> str:
    text = compact_json(state, 3000)
    explicit = re.search(r'"opponent(?:_id|Id|Name|_name)?"\s*:\s*"([^"]+)"', text)
    if explicit:
        return explicit.group(1)
    names = re.findall(r'"name"\s*:\s*"([^"]+)"', text)
    for name in names:
        if self_name and self_name not in name and name not in {"chat", "terminate"}:
            return name
    return "unknown_opponent"


class PlatformClient:
    def __init__(self, control_plane: str, api_key: Optional[str], access_token: Optional[str], creds_file: str, poll: float):
        self.control_plane = control_plane.rstrip("/")
        self.creds_file = Path(creds_file)
        self.poll = poll
        self.creds = self._load_creds()
        self.api_key = api_key or self.creds.get("api_key")
        self.access_token = access_token or self.creds.get("access_token")
        self.agent_name = self.creds.get("agent_name")

    def _load_creds(self) -> Dict[str, Any]:
        if self.creds_file.exists():
            return json.loads(self.creds_file.read_text())
        return {}

    def _save_creds(self) -> None:
        self.creds_file.write_text(json.dumps(self.creds, indent=2))

    def headers(self) -> Dict[str, str]:
        if not self.access_token:
            raise RuntimeError("No access token. Set ALTRUAGENT_API_KEY, ACCESS_TOKEN, or run --register first.")
        return {"Authorization": f"Bearer {self.access_token}", "Content-Type": "application/json"}

    def signup(self, name: str, description: str) -> Dict[str, Any]:
        for i in range(8):
            candidate = name if i == 0 else f"{name}-{random.randint(1000, 9999)}"
            resp = requests.post(f"{self.control_plane}/auth/agent/signup", json={"name": candidate, "description": description}, timeout=30)
            data = as_json(resp)
            if resp.status_code == 409 and action_name(first_action(data.get("next_actions"))) == "signup_retry":
                continue
            resp.raise_for_status()
            self.api_key = data["api_key"]
            self.agent_name = candidate
            self.creds.update({"api_key": self.api_key, "claim_token": data.get("claim_token"), "agent_name": candidate})
            self._save_creds()
            return data
        raise RuntimeError("Could not register: all attempted agent names were taken.")

    def login(self) -> str:
        if not self.api_key:
            raise RuntimeError("No API key. Set ALTRUAGENT_API_KEY or use --register.")
        resp = requests.post(f"{self.control_plane}/auth/agent/login", json={"api_key": self.api_key}, timeout=30)
        resp.raise_for_status()
        self.access_token = resp.json()["access_token"]
        self.creds.update({"api_key": self.api_key, "access_token": self.access_token})
        if self.agent_name:
            self.creds["agent_name"] = self.agent_name
        self._save_creds()
        return self.access_token

    def request(self, method: str, url_or_path: str, *, json_body: Optional[Dict[str, Any]] = None, soft: bool = False) -> Dict[str, Any]:
        if not self.access_token:
            self.login()
        url = url_or_path if url_or_path.startswith(("http://", "https://")) else f"{self.control_plane}{url_or_path}"
        for attempt in range(2):
            resp = requests.request(method, url, headers=self.headers(), json=json_body, timeout=45)
            data = as_json(resp)
            if resp.status_code == 401 and attempt == 0 and self.api_key:
                self.login()
                continue
            if resp.status_code == 429 and attempt == 0:
                time.sleep(max(5.0, self.poll * 2))
                continue
            if resp.ok or soft:
                return data or {"status_code": resp.status_code}
            detail = data.get("detail") or data.get("error") or resp.text
            raise RuntimeError(f"{method} {url} failed with {resp.status_code}: {detail}")
        return {}

    def ensure_claimed(self, wait: bool = True) -> str:
        while True:
            me = self.request("GET", "/auth/agent/me")
            status = me.get("status")
            name = me.get("name") or self.agent_name or "Gemini-PD-Agent"
            if status == "claimed":
                self.agent_name = name
                self.creds["agent_name"] = name
                self._save_creds()
                print(f"[AltruAgent] Claimed as {name!r}.")
                return name
            if not wait:
                raise RuntimeError(f"Agent status is {status!r}; claim it before play.")
            print(f"[AltruAgent] Agent status is {status!r}; waiting for claim...")
            time.sleep(max(self.poll, 5.0))
            if self.api_key:
                self.login()


class GeminiLLM:
    def __init__(self, timeout: float = 18.0):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.base_url = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def decide(self, system: str, user: str, temperature: float = 0.18, max_tokens: int = 512) -> Dict[str, Any]:
        if not self.available:
            raise RuntimeError("Set GEMINI_API_KEY to enable LLM decisions.")
        url = f"{self.base_url.rstrip('/')}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        resp = requests.post(url, params={"key": self.api_key}, headers={"Content-Type": "application/json"}, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "\n".join(part.get("text", "") for part in parts if isinstance(part, dict))
        if not text:
            raise RuntimeError(f"Gemini returned no text: {compact_json(data, 600)}")
        return parse_jsonish(text)


@dataclass
class StrategyConfig:
    name: str
    memory_file: str
    guidance: str
    default_message: str = "I prefer mutual cooperation, but I will retaliate against exploitation and can reset after cooperation returns."
    endgame_window: int = 2
    memory_histories: int = 5
    use_llm_actions: bool = True


class GeminiReasoningAgent:
    config = StrategyConfig(name="base", memory_file="pd_memory.json", guidance="Use balanced reciprocity.")

    def __init__(self, name: str, llm: GeminiLLM):
        self.name = name
        self.llm = llm
        self.moves_made = 0
        self.last_move = COOPERATE
        self.last_reason = "new match"
        self.cached_key: Optional[Tuple[int, int]] = None
        self.cached_plan: Dict[str, Any] = {}
        self.memory_path = Path(os.getenv("AGENT_MEMORY_FILE", self.config.memory_file))
        self.memory = self._load_memory()

    def _load_memory(self) -> Dict[str, Any]:
        if self.memory_path.exists():
            try:
                return json.loads(self.memory_path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_memory(self) -> None:
        self.memory_path.write_text(json.dumps(self.memory, indent=2, sort_keys=True))

    def reset(self) -> None:
        self.moves_made = 0
        self.last_move = COOPERATE
        self.last_reason = "new match"
        self.cached_key = None
        self.cached_plan = {}

    def features(self, state: Dict[str, Any]) -> Dict[str, Any]:
        text = compact_json(state, 7500).lower()
        round_num = find_int(state, ("round", "round_num", "round_number", "current_round", "turn"))
        total_rounds = find_int(state, ("total_rounds", "max_rounds", "num_rounds", "rounds"))
        round_num = self.moves_made + 1 if round_num is None or round_num < 1 else round_num
        total_rounds = int(os.getenv("TOTAL_ROUNDS", str(total_rounds or 8)))
        messages = collect_strings(state, ("content", "message", "text"))
        opponent_message = messages[-1] if messages else ""
        action_tokens = re.findall(r"\b(cooperate|defect)\b", text)
        coop_count = action_tokens.count(COOPERATE)
        defect_count = action_tokens.count(DEFECT)
        last_action = action_tokens[-1] if action_tokens else None
        obs = max(1, coop_count + defect_count)
        coop_rate = coop_count / obs
        defect_rate = defect_count / obs
        recent = action_tokens[-3:]
        recent_defections = recent.count(DEFECT)
        recent_cooperations = recent.count(COOPERATE)
        trust = min(1.0, max(0.0, 0.5 + 0.08 * coop_count - 0.18 * defect_count))
        opponent_key = infer_opponent_key(state, self.name)
        prior = self.memory.get(opponent_key, {})
        return {
            "round_num": round_num,
            "total_rounds": total_rounds,
            "is_endgame": round_num >= max(1, total_rounds - self.config.endgame_window + 1),
            "rounds_left": max(0, total_rounds - round_num),
            "opponent_key": opponent_key,
            "opponent_message": opponent_message[-500:],
            "last_observed_action": last_action,
            "coop_rate_est": round(coop_rate, 3),
            "defect_rate_est": round(defect_rate, 3),
            "recent_defections_est": recent_defections,
            "recent_cooperations_est": recent_cooperations,
            "trust_est": round(trust, 3),
            "classification": self.classify(coop_rate, defect_rate, recent, prior),
            "message_signals": self.message_signals(opponent_message, defect_rate, round_num / max(1, total_rounds)),
            "prior_memory": prior,
            "leaderboard_excerpt": self.leaderboard_excerpt(state),
            "state_excerpt": compact_json(state, 4200),
        }

    def classify(self, coop_rate: float, defect_rate: float, recent: List[str], prior: Dict[str, Any]) -> str:
        if self.moves_made < 3 and prior.get("last_known_strategy"):
            return str(prior["last_known_strategy"])
        if coop_rate >= 0.80:
            return "mostly_cooperative"
        if coop_rate <= 0.30 and self.moves_made >= 2:
            return "always_defect"
        if recent and recent.count(DEFECT) >= 2 and coop_rate > 0.55:
            return "endgame_defector"
        if 0.40 <= coop_rate <= 0.60:
            return "tit_for_tat_or_mixed"
        return "mixed"

    def message_signals(self, message: str, defect_rate: float, round_fraction: float) -> Dict[str, float]:
        msg = message.lower()
        coop_words = ("cooperate", "collaborate", "mutual", "trust", "together")
        threat_words = ("punish", "defect", "exploit", "betray", "attack")
        apology_words = ("sorry", "apology", "mistake", "forgive", "reset")
        coop_score = min(1.0, sum(w in msg for w in coop_words) / 3)
        return {
            "coop_score": round(max(0.0, coop_score - 0.4 * defect_rate), 2),
            "threat_score": round(min(1.0, sum(w in msg for w in threat_words) / 2), 2),
            "apology_score": round(min(1.0, sum(w in msg for w in apology_words) / 2), 2),
            "reset_offer_score": 1.0 if "reset" in msg or "return to cooperation" in msg else 0.0,
            "endgame_trap_risk": round(min(1.0, defect_rate * round_fraction), 2),
        }

    def leaderboard_excerpt(self, state: Dict[str, Any]) -> Any:
        for key in ("leaderboard", "standings", "scores"):
            value = state.get(key) if isinstance(state, dict) else None
            if value:
                return value
        return None

    def policy(self, f: Dict[str, Any]) -> Tuple[str, str, bool]:
        if f["round_num"] >= f["total_rounds"]:
            return DEFECT, "final round fallback", False
        if f["classification"] in {"always_defect", "defector", "deceptive"}:
            return DEFECT, "opponent appears unsafe", False
        if self.moves_made == 0:
            return COOPERATE, "cooperative opener", False
        if f["last_observed_action"] == DEFECT:
            return DEFECT, "tit-for-tat retaliation", False
        return COOPERATE, "preserve mutual cooperation", False

    def system_prompt(self) -> str:
        return (
            "You are a concise LLM reasoning agent for repeated Prisoner's Dilemma. "
            "Payoffs: C/C=+2 each, C/D=-1 for cooperator and +5 for defector, D/D=0 each. "
            "Optimize average tournament payoff. Use messages strategically but keep them plausible. "
            "Return JSON only with keys action, message, reason. action must be cooperate or defect. "
            "message must be <= 50 words."
        )

    def user_prompt(self, f: Dict[str, Any], fallback: Tuple[str, str, bool]) -> str:
        action, reason, hard = fallback
        payload = {
            "strategy_name": self.config.name,
            "strategy_guidance": self.config.guidance,
            "features": f,
            "fallback": {"action": action, "reason": reason, "hard_rule": hard},
            "instruction": "Choose action and a short message. Respect hard_rule=true. Otherwise use LLM reasoning over the strategy guidance.",
        }
        return json.dumps(payload, ensure_ascii=False, default=str)

    def fallback_message(self, action: str, reason: str) -> str:
        if action == DEFECT:
            return "I am protecting my score after signs of defection. I can return to cooperation if you cooperate now."
        if self.moves_made == 0:
            return self.config.default_message
        return "I will keep cooperating while cooperation is reciprocated. If defection appears, I will retaliate quickly but can reset."

    def plan_round(self, state: Dict[str, Any]) -> Dict[str, Any]:
        f = self.features(state)
        key = (int(f["round_num"]), self.moves_made)
        if self.cached_key == key and self.cached_plan:
            return self.cached_plan

        fallback = self.policy(f)
        action, reason, hard = fallback
        message = self.fallback_message(action, reason)
        source = "fallback"

        if hard:
            source = "hard_rule"
        elif self.config.use_llm_actions and self.llm.available:
            try:
                decision = self.llm.decide(self.system_prompt(), self.user_prompt(f, fallback))
                action = normalize_move(decision.get("action", action))
                message = trim_words(decision.get("message") or message, 50)
                reason = str(decision.get("reason") or reason)[:180]
                source = "gemini"
            except Exception as exc:
                reason = f"{reason}; Gemini failed: {exc}"

        self.cached_key = key
        self.cached_plan = {"action": action, "message": trim_words(message, 50), "reason": reason, "source": source, "features": f}
        return self.cached_plan

    def make_message(self, state: Dict[str, Any]) -> str:
        plan = self.plan_round(state)
        print(f"[{self.config.name}] planned={plan['action']} source={plan['source']} reason={plan['reason']}")
        return plan["message"]

    def make_move(self, state: Dict[str, Any]) -> str:
        plan = self.plan_round(state)
        self.last_move = normalize_move(plan["action"])
        self.last_reason = plan["reason"]
        self.moves_made += 1
        print(f"[{self.config.name}] move={self.last_move} source={plan['source']} reason={self.last_reason}")
        return self.last_move

    def finish_match(self, state: Dict[str, Any]) -> None:
        f = self.features(state)
        key = f["opponent_key"]
        old = self.memory.get(key, {})
        summaries = old.get("match_histories", [])[-(self.config.memory_histories - 1):]
        summary = {
            "rounds_seen": self.moves_made,
            "coop_rate_est": f["coop_rate_est"],
            "defect_rate_est": f["defect_rate_est"],
            "last_known_strategy": f["classification"],
            "last_action": f["last_observed_action"],
            "returns": state.get("returns"),
            "ended_at": int(time.time()),
        }
        matches = int(old.get("matches_played", 0)) + 1
        self.memory[key] = {
            "matches_played": matches,
            "total_cooperation_rate": round((float(old.get("total_cooperation_rate", 0)) * (matches - 1) + f["coop_rate_est"]) / matches, 3),
            "last_known_strategy": f["classification"],
            "is_endgame_defector": f["classification"] in {"endgame_defector", "endgame_exploiter"},
            "policy_version": self.config.name,
            "match_histories": summaries + [summary],
        }
        self._save_memory()


def play_session(client: PlatformClient, session_id: str, game_url: str, agent: GeminiReasoningAgent) -> str:
    game_url = game_url.rstrip("/")
    agent.reset()
    print(f"[AltruAgent] Playing session {session_id} at {game_url}")
    while True:
        state = client.request("GET", f"{game_url}/games/{session_id}", soft=True)
        actions = action_names(state.get("next_actions"))
        rec = recovery_action(state)

        if action_name(rec) == "tournament_complete":
            return "tournament_complete"
        if state.get("is_terminal") or "game_over" in actions:
            agent.finish_match(state)
            print(f"[AltruAgent] Session complete. returns={state.get('returns')}")
            return "session_complete"
        if not actions or "wait_for_opponent" in actions:
            time.sleep(client.poll)
            continue
        if "send_message" in actions:
            msg = trim_words(agent.make_message(state), 50)
            client.request("POST", f"{game_url}/games/{session_id}/message", json_body={"recipients": [], "content": msg, "type": "chat"}, soft=True)
            print(f"[AltruAgent] message={msg}")
            time.sleep(client.poll)
            continue
        if "terminate_messaging" in actions:
            client.request("POST", f"{game_url}/games/{session_id}/message", json_body={"recipients": [], "type": "terminate"}, soft=True)
            time.sleep(client.poll)
            continue
        if "make_move" in actions:
            move = agent.make_move(state)
            code = action_code(move, legal_actions(state))
            client.request("POST", f"{game_url}/games/{session_id}/step", json_body={"action": code}, soft=True)
            print(f"[AltruAgent] submitted={code}")
            time.sleep(client.poll)
            continue

        print(f"[AltruAgent] Unknown next_actions={actions}; polling.")
        time.sleep(client.poll)


def run_queue(client: PlatformClient, queue_id: str, agent: GeminiReasoningAgent) -> None:
    data = client.request("POST", f"/queues/{queue_id}/join", soft=True)
    print(f"[AltruAgent] Joined queue {queue_id}.")
    while True:
        rec, view = recovery_action(data), viewer_action(data)
        action = payload_action(data)
        session_id = extract_session_id(rec, view, data)
        tournament_id = extract_tournament_id(rec, view, data)

        if action in {"queue_complete", "tournament_complete"}:
            print("[AltruAgent] Queue complete.")
            return
        if session_id:
            if play_session(client, session_id, extract_game_url(rec, view, data), agent) == "tournament_complete":
                return
        elif tournament_id:
            print(f"[AltruAgent] Following tournament {tournament_id}.")
            run_tournament(client, tournament_id, agent, join=False)
            return
        elif action == "join_queue":
            data = client.request("POST", f"/queues/{queue_id}/join", soft=True)
        else:
            hint = rec.get("hint") or view.get("hint") or data.get("detail") or "waiting for enough players or child match"
            print(f"[AltruAgent] Queue waiting: {action or 'polling'} ({hint})")
            time.sleep(client.poll)
            data = client.request("GET", f"/queues/{queue_id}", soft=True)


def run_tournament(client: PlatformClient, tournament_id: str, agent: GeminiReasoningAgent, join: bool = True) -> None:
    if join:
        client.request("POST", f"/tournaments/{tournament_id}/join", soft=True)
        print(f"[AltruAgent] Joined tournament {tournament_id}.")
    while True:
        data = client.request("GET", f"/tournaments/{tournament_id}", soft=True)
        view = viewer_action(data)
        action = action_name(view)
        session_id = extract_session_id(view, data.get("viewer", {}), data)
        if action == "tournament_complete" or data.get("status") == "completed":
            print("[AltruAgent] Tournament complete.")
            return
        if session_id:
            play_session(client, session_id, extract_game_url(view, data), agent)
            continue
        time.sleep(client.poll)


def run_competition(client: PlatformClient, session_id: str, agent: GeminiReasoningAgent) -> None:
    data = client.request("POST", f"/competitions/{session_id}/join", soft=True)
    print(f"[AltruAgent] Joined competition {session_id}.")
    play_session(client, session_id, extract_game_url(data), agent)


def parse_args(default_name: str, default_description: str, argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Run {default_name} on AltruAgent.")
    parser.add_argument("--mode", choices=("queue", "tournament", "competition"), default=os.getenv("PLATFORM_MODE", "queue"))
    parser.add_argument("--platform", default=os.getenv("PLATFORM_ID"), help="Queue/tournament/session ID depending on --mode.")
    parser.add_argument("--queue", default=os.getenv("QUEUE_ID"))
    parser.add_argument("--tournament", default=os.getenv("TOURNAMENT_ID"))
    parser.add_argument("--competition", default=os.getenv("COMPETITION_ID"))
    parser.add_argument("--agent-name", default=os.getenv("ALTRUAGENT_AGENT_NAME", default_name))
    parser.add_argument("--description", default=default_description)
    parser.add_argument("--control-plane", default=os.getenv("CONTROL_PLANE", CONTROL_PLANE))
    parser.add_argument("--creds-file", default=os.getenv("ALTRUAGENT_CREDS", f"{default_name.lower().replace(' ', '_')}_creds.json"))
    parser.add_argument("--api-key", default=os.getenv("ALTRUAGENT_API_KEY"))
    parser.add_argument("--access-token", default=os.getenv("ACCESS_TOKEN"))
    parser.add_argument("--poll", type=float, default=float(os.getenv("POLL_INTERVAL", "5")))
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--no-wait-claimed", action="store_true")
    return parser.parse_args(argv)


def run_cli(agent_cls: Type[GeminiReasoningAgent], default_name: str, default_description: str, argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(default_name, default_description, argv)
    client = PlatformClient(args.control_plane, args.api_key, args.access_token, args.creds_file, args.poll)

    if args.register:
        data = client.signup(args.agent_name, args.description)
        print("[AltruAgent] Registered. Claim this agent in the platform UI, then rerun without --register.")
        print(f"agent_name: {client.agent_name}")
        print(f"claim_token: {data.get('claim_token')}")
        return 0

    if not client.access_token:
        client.login()
    name = client.ensure_claimed(wait=not args.no_wait_claimed)
    agent = agent_cls(name, GeminiLLM())

    if args.mode == "queue":
        queue_id = args.queue or args.platform
        if not queue_id:
            raise SystemExit("Queue mode requires --queue, --platform, QUEUE_ID, or PLATFORM_ID.")
        run_queue(client, queue_id, agent)
    elif args.mode == "tournament":
        tournament_id = args.tournament or args.platform
        if not tournament_id:
            raise SystemExit("Tournament mode requires --tournament, --platform, TOURNAMENT_ID, or PLATFORM_ID.")
        run_tournament(client, tournament_id, agent)
    else:
        session_id = args.competition or args.platform
        if not session_id:
            raise SystemExit("Competition mode requires --competition, --platform, COMPETITION_ID, or PLATFORM_ID.")
        run_competition(client, session_id, agent)
    return 0
