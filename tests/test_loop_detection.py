"""Tests for [agent] max_looping_rounds loop detection (Agent.act()).

Covers the per-round signature, the consecutive-repeat counter, the
once-per-turn warning + steering message and the config plumbing. Detection
is disabled when the limit is 0/unset, so the historical behavior is
unchanged for agents that do not opt in.
"""

from types import SimpleNamespace

import src.live_ai as live_ai_mod
from tests.test_live_ai import _BareAgent, _bare_act_agent


def _loop_agent(rounds, limit):
    """A scripted act() agent with an explicit loop-detection limit."""
    agent = _bare_act_agent(rounds)
    agent._max_looping_rounds = limit
    return agent


def _steering_messages(agent):
    return [m for m in agent._messages
            if m.get("content") == live_ai_mod.LOOP_STEERING_PROMPT]


# ------------------------------------------------------------ _round_signature


def test_round_signature_encodes_tool_name_and_arguments():
    sig = live_ai_mod.Agent._round_signature(
        "", [{"name": "get_time", "arguments": "{}"}])
    assert sig == ('[["get_time", "{}"]]', "")
    # The tool signature ignores the assistant preamble ...
    assert live_ai_mod.Agent._round_signature(
        "preamble", [{"name": "get_time", "arguments": "{}"}])[0] == sig[0]
    # ... but different arguments produce a different tool signature.
    assert sig[0] != live_ai_mod.Agent._round_signature(
        "", [{"name": "get_time", "arguments": '{"tz": "utc"}'}])[0]


def test_round_signature_encodes_assistant_text_for_tool_free_rounds():
    assert live_ai_mod.Agent._round_signature("hello", []) == ("", "hello")
    assert live_ai_mod.Agent._round_signature("  hello  ", []) == ("", "hello")


# --------------------------------------------------------------- _detect_loop


def test_detect_loop_disabled_when_limit_zero():
    agent = _BareAgent()
    agent._max_looping_rounds = 0
    calls = [{"name": "get_time", "arguments": "{}"}]
    for _ in range(10):
        assert agent._detect_loop("", calls) is False


def test_detect_loop_triggers_on_repeated_tool_calls():
    agent = _BareAgent()
    agent._max_looping_rounds = 3
    calls = [{"name": "get_time", "arguments": "{}"}]
    assert agent._detect_loop("", calls) is False  # round 1
    assert agent._detect_loop("", calls) is False  # round 2
    assert agent._detect_loop("", calls) is True   # round 3 == threshold


def test_detect_loop_triggers_on_repeated_assistant_text():
    agent = _BareAgent()
    agent._max_looping_rounds = 2
    assert agent._detect_loop("same answer", []) is False
    assert agent._detect_loop("same answer", []) is True


def test_detect_loop_resets_on_a_different_round():
    agent = _BareAgent()
    agent._max_looping_rounds = 3
    calls = [{"name": "get_time", "arguments": "{}"}]
    agent._detect_loop("", calls)          # 1
    agent._detect_loop("", calls)          # 2
    # A different round breaks the streak ...
    assert agent._detect_loop("", [{"name": "web_search",
                                    "arguments": "{}"}]) is False
    # ... and the counter restarts from 1.
    assert agent._detect_loop("", calls) is False
    assert agent._detect_loop("", calls) is False
    assert agent._detect_loop("", calls) is True


def test_detect_loop_reports_only_once_per_streak():
    agent = _BareAgent()
    agent._max_looping_rounds = 2
    calls = [{"name": "get_time", "arguments": "{}"}]
    assert agent._detect_loop("", calls) is False
    assert agent._detect_loop("", calls) is True   # reported
    assert agent._detect_loop("", calls) is False  # not re-reported
    assert agent._detect_loop("", calls) is False


# ------------------------------------------------------------------ act() wiring


def test_act_injects_steering_message_once_on_loop():
    """Three identical tool rounds trigger exactly one steering message."""
    calls = [{"id": "c1", "name": "get_time", "arguments": "{}"}]
    agent = _loop_agent([
        ("", calls),
        ("", calls),
        ("", calls),
        ("It is 12:00", []),
    ], limit=3)
    agent._tool_impls = {"get_time": lambda **kw: "12:00"}
    agent.act("What time is it?")
    assert len(_steering_messages(agent)) == 1
    # The turn still ends with the model's final answer.
    assert agent._messages[-1] == {"role": "assistant", "content": "It is 12:00"}


def test_act_no_steering_when_limit_disabled():
    calls = [{"id": "c1", "name": "get_time", "arguments": "{}"}]
    agent = _loop_agent([
        ("", calls),
        ("", calls),
        ("", calls),
        ("done", []),
    ], limit=0)
    agent._tool_impls = {"get_time": lambda **kw: "12:00"}
    agent.act("hi")
    assert _steering_messages(agent) == []


def test_act_no_steering_below_threshold():
    calls = [{"id": "c1", "name": "get_time", "arguments": "{}"}]
    agent = _loop_agent([
        ("", calls),
        ("", calls),
        ("done", []),
    ], limit=5)
    agent._tool_impls = {"get_time": lambda **kw: "12:00"}
    agent.act("hi")
    assert _steering_messages(agent) == []


def test_act_resets_loop_state_between_turns():
    """A fresh turn must not inherit the previous turn's repeat counter."""
    calls = [{"id": "c1", "name": "get_time", "arguments": "{}"}]
    agent = _loop_agent([
        ("", calls),
        ("", calls),
        ("", calls),
        ("first", []),
        ("", calls),
        ("second", []),
    ], limit=3)
    agent._tool_impls = {"get_time": lambda **kw: "12:00"}
    agent.act("turn one")
    assert len(_steering_messages(agent)) == 1
    agent.act("turn two")
    # The second turn only ran one identical round: no new steering.
    assert len(_steering_messages(agent)) == 1


# ------------------------------------------------------------- monitor event


def test_steer_out_of_loop_records_monitor_event(monkeypatch):
    recorded = []

    class FakeMonitor:
        def record(self, agent, event, **fields):
            recorded.append((agent, event, fields))

    monkeypatch.setattr(live_ai_mod, "get_monitor", lambda: FakeMonitor())
    monkeypatch.setattr(live_ai_mod, "_current_agent_name", lambda: "worker")
    agent = _bare_act_agent([("done", [])])
    agent._loop_repeat_count = 3
    agent._steer_out_of_loop(2)
    assert recorded == [("worker", "loop_detected",
                         {"round": 2, "repeats": 3})]
    assert agent._messages[-1] == {
        "role": "user", "content": live_ai_mod.LOOP_STEERING_PROMPT}


# --------------------------------------------------------------- config plumbing


def test_max_looping_rounds_read_from_config(monkeypatch, tmp_path):
    from tests.test_agent_isolation import _offline_agent

    agent = _offline_agent(monkeypatch, tmp_path,
                           agent_overrides={"max_looping_rounds": 7})
    assert agent._max_looping_rounds == 7


def test_max_looping_rounds_defaults_to_zero_when_unset(monkeypatch, tmp_path):
    from tests.test_agent_isolation import _offline_agent

    agent = _offline_agent(monkeypatch, tmp_path)  # no max_looping_rounds key
    assert agent._max_looping_rounds == 0


def test_max_looping_rounds_zero_or_negative_disables(monkeypatch, tmp_path):
    from tests.test_agent_isolation import _offline_agent

    for value in (0, -5):
        agent = _offline_agent(monkeypatch, tmp_path,
                               agent_overrides={"max_looping_rounds": value})
        assert agent._max_looping_rounds == 0
