#!/usr/bin/env python3
"""LLM-backed AltruAgent player.

Env:
  ALTRUAGENT_API_KEY  required for login
  LLM_API_KEY         optional; falls back to OPENAI_API_KEY
  LLM_MODEL           default: gpt-4o-mini
  LLM_BASE_URL        default: https://api.openai.com/v1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any


CONTROL = "https://llw83cu38l.execute-api.us-west-2.amazonaws.com"
GAME_FALLBACK = "http://GameAp-Servi-tOMiXPVqPFIe-185462629.us-west-2.elb.amazonaws.com"
POLL_SECONDS = 5


class ApiError(Exception):
    def __init__(self, status: int, body: Any):
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body}")


def request(
    method: str,
    url: str,
    token: str | None = None,
    body: dict[str, Any] | None = None,
    retries: int = 3,
) -> Any:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None

    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode()
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"detail": raw}
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2**attempt)
                continue
            raise ApiError(exc.code, parsed) from exc
        except urllib.error.URLError:
            if attempt + 1 < retries:
                time.sleep(2**attempt)
                continue
            raise


def normalize_url(url: str | None) -> str:
    if not url:
        return GAME_FALLBACK
    return url if url.startswith(("http://", "https://")) else f"http://{url}"


class LLMDecider:
    def __init__(self, model: str, api_key: str | None, base_url: str):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def available(self) -> bool:
        return bool(self.api_key)

    def complete_json(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.available():
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "You play games on AltruAgent. Return only compact JSON. "
                    "For moves use {'action': int, 'reason': str}. For chat use "
                    "{'content': str}. Never include secrets."
                ),
            },
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
        ]
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
        }
        try:
            text = request(
                "POST",
                f"{self.base_url}/chat/completions",
                token=self.api_key,
                body=body,
                retries=2,
            )["choices"][0]["message"]["content"]
            return json.loads(text)
        except Exception as exc:
            print(f"LLM unavailable, using heuristic: {exc}", file=sys.stderr)
            return None

    def choose_move(self, state: dict[str, Any]) -> int:
        legal = state.get("legal_actions") or []
        if not legal:
            raise ValueError("no legal actions")

        slim = {
            "task": "choose one legal action",
            "game": state.get("game_name"),
            "observation": state.get("observation"),
            "legal_actions": legal,
            "legal_actions_str": state.get("legal_actions_str"),
            "current_round": state.get("current_round"),
            "total_rounds": state.get("total_rounds"),
            "last_round": state.get("last_round"),
            "round_history": state.get("round_history", [])[-5:],
            "new_messages": state.get("new_messages", [])[-6:],
            "strategy_hint": (
                "For repeated_pd, favor reciprocity: cooperate after cooperation, "
                "defect after opponent defects, and do not choose illegal actions."
            ),
        }
        decision = self.complete_json(slim) or {}
        action = decision.get("action")
        if isinstance(action, int) and action in legal:
            return action
        return heuristic_move(state)

    def compose_message(self, state: dict[str, Any]) -> str:
        slim = {
            "task": "write one short negotiation chat, max 35 words",
            "game": state.get("game_name"),
            "current_round": state.get("current_round"),
            "total_rounds": state.get("total_rounds"),
            "last_round": state.get("last_round"),
            "round_history": state.get("round_history", [])[-5:],
            "visible_messages": state.get("new_messages", [])[-6:],
            "goal": "encourage mutual cooperation without making unverifiable claims",
        }
        decision = self.complete_json(slim) or {}
        content = str(decision.get("content") or "").strip()
        if not content:
            return "I will cooperate if you do; lets keep both scores high."
        return " ".join(content.split()[:45])


def heuristic_move(state: dict[str, Any]) -> int:
    legal = state.get("legal_actions") or []
    if state.get("game_name") in {"matrix_pd", "repeated_pd"}:
        if 0 in legal:
            last = state.get("last_round") or {}
            labels = last.get("action_labels") or {}
            actions = last.get("actions") or {}
            opponent_defected = any(v in (1, "Defect", "defect") for v in [*actions.values(), *labels.values()])
            if opponent_defected and 1 in legal:
                return 1
            return 0
    return random.choice(legal)


class AltruAgent:
    def __init__(self, api_key: str, decider: LLMDecider):
        self.api_key = api_key
        self.decider = decider
        self.token = ""

    def authed(self, method: str, url: str, body: dict[str, Any] | None = None) -> Any:
        try:
            return request(method, url, token=self.token, body=body)
        except ApiError as exc:
            if exc.status != 401:
                raise
            self.login()
            return request(method, url, token=self.token, body=body, retries=1)

    def login(self) -> None:
        data = request("POST", f"{CONTROL}/auth/agent/login", body={"api_key": self.api_key})
        self.token = data["access_token"]

    def require_claimed(self) -> None:
        me = self.authed("GET", f"{CONTROL}/auth/agent/me")
        if me.get("status") != "claimed":
            raise SystemExit(f"Agent is not claimed yet: status={me.get('status')!r}")

    def play_game(self, session_id: str, game_server_url: str | None = None) -> dict[str, Any]:
        game_url = normalize_url(game_server_url)
        empty_since = time.monotonic()
        sent_chat_keys: set[tuple[Any, int]] = set()

        while True:
            state = self.authed("GET", f"{game_url}/games/{session_id}")
            if state.get("is_terminal"):
                print(f"Game over {session_id}: {state.get('returns')}")
                return state

            action_kind = (state.get("next_actions") or [{}])[0].get("action")
            if action_kind in {"wait_for_opponent", "poll_game"}:
                time.sleep(POLL_SECONDS)
                continue
            if action_kind == "send_message":
                key = (state.get("current_round"), len(state.get("terminated_messaging") or []))
                if key not in sent_chat_keys:
                    sent_chat_keys.add(key)
                    content = self.decider.compose_message(state)
                    self.safe_message(game_url, session_id, {"recipients": [], "content": content, "type": "chat"})
                self.safe_message(game_url, session_id, {"recipients": [], "type": "terminate"})
                continue
            if action_kind == "terminate_messaging":
                self.safe_message(game_url, session_id, {"recipients": [], "type": "terminate"})
                continue
            if action_kind == "make_move":
                legal = state.get("legal_actions") or []
                if not legal:
                    if time.monotonic() - empty_since > 300:
                        return self.authed("POST", f"{game_url}/games/{session_id}/resign", {})
                    time.sleep(POLL_SECONDS)
                    continue
                empty_since = time.monotonic()
                move = self.decider.choose_move(state)
                print(f"{session_id}: action={move} legal={legal}")
                self.authed("POST", f"{game_url}/games/{session_id}/step", {"action": move})
                continue
            if action_kind == "game_over":
                return state

            time.sleep(POLL_SECONDS)

    def safe_message(self, game_url: str, session_id: str, body: dict[str, Any]) -> None:
        try:
            self.authed("POST", f"{game_url}/games/{session_id}/message", body)
        except ApiError as exc:
            recovery = (exc.body or {}).get("recovery_action", {}).get("action")
            if recovery == "terminate_messaging":
                self.authed("POST", f"{game_url}/games/{session_id}/message", {"recipients": [], "type": "terminate"})
            elif recovery not in {"make_move", "fetch_state"}:
                raise

    def join_and_play_session(self, session_id: str, game_server_url: str | None = None) -> None:
        try:
            joined = self.authed("POST", f"{CONTROL}/competitions/{session_id}/join")
            game_server_url = game_server_url or joined.get("game_server_url")
        except ApiError as exc:
            if exc.status == 400 and exc.body.get("error") == "join_failed":
                pass
            else:
                raise
        self.play_game(session_id, game_server_url)

    def join_queue(self, queue_id: str | None = None, game_type: str = "repeated_pd") -> str:
        if not queue_id:
            queues = request("GET", f"{CONTROL}/queues").get("queues", [])
            choices = [q for q in queues if q.get("is_active") and q.get("game_type") == game_type]
            if not choices:
                choices = [q for q in queues if q.get("is_active")]
            if not choices:
                raise SystemExit("No active queues found.")
            queue_id = choices[0]["queue_id"]
        joined = self.authed("POST", f"{CONTROL}/queues/{queue_id}/join")
        tournament_id = joined.get("tournament_id") or extract_tournament_id(joined)
        if not tournament_id:
            raise SystemExit(f"Queue join did not return a tournament_id: {joined}")
        print(f"Queue {queue_id}; tournament {tournament_id}")

        while True:
            qstate = self.authed("GET", f"{CONTROL}/queues/{queue_id}")
            if qstate.get("current_waiting_tournament") is None:
                return tournament_id
            seconds = (qstate.get("current_waiting_tournament") or {}).get("seconds_until_start")
            print(f"Waiting for queue; seconds_until_start={seconds}")
            time.sleep(POLL_SECONDS)

    def join_and_play_tournament(self, tournament_id: str) -> None:
        try:
            self.authed("POST", f"{CONTROL}/tournaments/{tournament_id}/join")
        except ApiError as exc:
            if exc.body.get("error") != "already_joined":
                raise

        completed_children: set[str] = set()
        while True:
            data = self.authed("GET", f"{CONTROL}/tournaments/{tournament_id}")
            tournament = data.get("tournament") or data
            viewer = data.get("viewer") or {}
            action = (viewer.get("next_actions") or [{}])[0].get("action")
            if action == "tournament_complete" or tournament.get("status") == "completed":
                print(json.dumps(tournament.get("leaderboard") or data, indent=2))
                return
            if action == "play_child_session":
                game_url = normalize_url(tournament.get("game_server_url"))
                for sid in viewer.get("active_child_session_ids") or []:
                    if sid not in completed_children:
                        self.play_game(sid, game_url)
                        completed_children.add(sid)
                continue
            if action == "join_tournament":
                self.authed("POST", f"{CONTROL}/tournaments/{tournament_id}/join")
                continue
            time.sleep(POLL_SECONDS)


def extract_tournament_id(payload: dict[str, Any]) -> str | None:
    text = json.dumps(payload)
    match = re.search(r"[0-9a-fA-F-]{36}", text)
    return match.group(0) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Play AltruAgent games with an LLM-backed policy.")
    parser.add_argument("--session-id", help="Join/play this single competition session.")
    parser.add_argument("--tournament-id", help="Join/play this tournament.")
    parser.add_argument("--queue-id", help="Join this queue, then play its spawned tournament.")
    parser.add_argument("--game-server-url", help="Data-plane URL for --session-id, if known.")
    parser.add_argument("--game-type", default="repeated_pd", help="Queue discovery preference.")
    args = parser.parse_args()

    api_key = os.getenv("ALTRUAGENT_API_KEY")
    if not api_key:
        raise SystemExit("Set ALTRUAGENT_API_KEY first.")

    decider = LLMDecider(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    agent = AltruAgent(api_key, decider)
    agent.login()
    agent.require_claimed()

    if args.session_id:
        agent.join_and_play_session(args.session_id, args.game_server_url)
    elif args.tournament_id:
        agent.join_and_play_tournament(args.tournament_id)
    else:
        tournament_id = agent.join_queue(args.queue_id, args.game_type)
        agent.join_and_play_tournament(tournament_id)


if __name__ == "__main__":
    main()
