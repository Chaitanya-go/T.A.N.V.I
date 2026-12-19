"""
tests/test_multistep_and_spotify.py — Multi-step continuation ("open Spotify and play Alphas" no longer
stops after step one), moondream bounding-box order, and the spotify_play action. Offline: fake LLM,
fake hands/UIA, no real apps (tests/conftest.py blocks launches).
"""

from unittest.mock import MagicMock, patch

import pytest

from tanvi.actions.apps import _pick_spotify_play_button
from tanvi.actions.controller import DesktopController
from tanvi.agent.approvals import ApprovalStore
from tanvi.agent.orchestrator import TanviOrchestrator, _needs_more_steps
from tanvi.actions.call import parse_action
from tanvi.perception.local_vision import LocalVisionEngine
from tanvi.safety.gate import ActionGate


# ---------------------------------------------------------------------------
# Multi-step continuation
# ---------------------------------------------------------------------------

class ScriptedLLM:
    """Each chat_stream call plays the next scripted step: (tool_calls, text)."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.prompts = []
        self.system_prompt = "sys"
        self.history = [{"role": "system", "content": "sys"}]
        self.last_tool_calls = []

    def chat_stream(self, prompt, image_bytes=None, tools=None):
        self.prompts.append(prompt)
        calls, text = self.steps.pop(0) if self.steps else ([], "")
        self.last_tool_calls = calls
        return iter([text] if text else [])


def _tool(name, param, cid):
    return {"name": name, "args": {"param": param}, "id": cid}


def _orch(llm_steps):
    hands = MagicMock()
    hands.execute_action.side_effect = lambda call, **kw: {"success": True, "verified": True, "message": f"did {call.name}"}
    orch = object.__new__(TanviOrchestrator)
    orch.permission_ttl_seconds = 45.0
    orch.native_tools_enabled = True
    orch.hud = None
    orch.panic_monitor = None
    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()
    orch.hands = hands
    orch.approvals = ApprovalStore()
    orch.action_gate = ActionGate(dry_run=False, hands=hands, approval_store=orch.approvals)
    orch.llm = ScriptedLLM(llm_steps)
    orch._handle_runtime_command = lambda _t: None
    return orch, hands


def _ran(hands):
    return [c.args[0].as_legacy_string() for c in hands.execute_action.call_args_list]


def test_open_then_play_continues_after_first_step():
    orch, hands = _orch([
        ([_tool("open_app", "Spotify", "a")], "Opening Spotify."),
        ([_tool("spotify_play", "Alphas", "b")], ""),
    ])
    res = orch.process_text_turn("Open Spotify and search for the song Alphas and play it")
    assert _ran(hands) == ["open_app: Spotify", "spotify_play: Alphas"]
    assert res["status"] == "complete"
    assert "Done so far: open_app: Spotify" in orch.llm.prompts[1]
    assert "Do not repeat steps" in orch.llm.prompts[1]


def test_model_can_finish_after_continuation_without_more_actions():
    orch, hands = _orch([
        ([_tool("open_app", "Notepad", "a")], ""),
        ([_tool("type", "hello", "b")], ""),
        ([], "Done, I opened Notepad and typed hello."),
    ])
    res = orch.process_text_turn("open notepad and then type hello")
    assert _ran(hands)[0] == "open_app: Notepad"
    assert res["status"] == "complete"
    assert len(orch.llm.prompts) == 3


def test_single_step_request_does_not_continue():
    orch, hands = _orch([([_tool("open_app", "Spotify", "a")], "Opening Spotify.")])
    orch.process_text_turn("Open Spotify")
    assert len(orch.llm.prompts) == 1
    assert _ran(hands) == ["open_app: Spotify"]


def test_repeated_identical_step_stops_continuation():
    orch, hands = _orch([([_tool("open_app", "Spotify", "a")], "")] * 6)
    orch.process_text_turn("Open Spotify and play Alphas")
    assert len(orch.llm.prompts) == 2  # first step + one continuation that repeated itself
    assert _ran(hands).count("open_app: Spotify") == 2


def test_terminal_actions_end_the_turn():
    orch, hands = _orch([([_tool("play_youtube", "Alphas", "a")], "Playing.")])
    orch.process_text_turn("play Alphas and turn it up")
    assert len(orch.llm.prompts) == 1


def test_continuation_is_bounded():
    steps = [([_tool("scroll", f"down {i}", f"s{i}")], "") for i in range(10)]
    orch, hands = _orch(steps)
    orch.process_text_turn("scroll down and keep scrolling and scroll more")
    assert len(orch.llm.prompts) <= 6


def test_needs_more_steps_rules():
    assert _needs_more_steps("open Spotify and play Alphas", [parse_action("open_app: Spotify")])
    assert not _needs_more_steps("open Spotify", [parse_action("open_app: Spotify")])
    assert not _needs_more_steps("open Spotify and play Alphas", [parse_action("spotify_play: Alphas")])


# ---------------------------------------------------------------------------
# Moondream box order
# ---------------------------------------------------------------------------

def _engine(model):
    eng = LocalVisionEngine.__new__(LocalVisionEngine)
    eng.model_name = model
    return eng


def test_moondream_boxes_are_x_first():
    eng = _engine("moondream")
    # The real answer from the Send-button run: box x 0.45-0.78, y 0.12-0.34 -> center (615, 230)
    assert eng._extract_coordinates("[0.45, 0.12, 0.78, 0.34]") == (615, 230)
    assert eng._extract_coordinates("[450, 120, 780, 340]") == (615, 230)


def test_other_detection_models_keep_y_first():
    eng = _engine("paligemma")
    assert eng._extract_coordinates("[0.42, 0.25, 0.58, 0.39]") == (320, 500)


def test_points_are_unchanged():
    eng = _engine("moondream")
    assert eng._extract_coordinates("[450, 120]") == (450, 120)
    assert eng._extract_coordinates('{"x": 300, "y": 700}') == (300, 700)


# ---------------------------------------------------------------------------
# spotify_play
# ---------------------------------------------------------------------------

def test_pick_play_button():
    controls = [{"name": "Shuffle"}, {"name": "Play"}, {"name": "Play Alphas by Ritviz"}, {"name": "Playlist"}]
    assert _pick_spotify_play_button(controls, ["alphas"]) == "Play Alphas by Ritviz"
    assert _pick_spotify_play_button([{"name": "Play"}, {"name": "Add to queue"}], ["alphas"]) == "Play"
    assert _pick_spotify_play_button([{"name": "Pause"}, {"name": "Shuffle"}], ["alphas"]) is None


@pytest.fixture
def spotify_hands():
    uia = MagicMock()
    uia.is_available.return_value = True
    uia.list_controls.return_value = [{"name": "Shuffle"}, {"name": "Play Alphas by Ritviz"}]
    uia.click_control.return_value = {"success": True}
    hands = DesktopController(uia=uia)
    hands._foreground_launch_identity = MagicMock(return_value={"hwnd": 4040, "pid": 41, "process": "spotify.exe"})
    hands._bring_window_to_foreground = MagicMock(return_value=4040)
    titles = iter(["Spotify Premium", "Alphas - Ritviz"])
    hands.get_foreground_window_info = lambda: {"success": True, "active_title": next(titles, "Alphas - Ritviz")}
    with patch("tanvi.actions.apps.time.sleep"):
        yield hands, uia


def test_spotify_play_searches_presses_play_and_verifies(spotify_hands, blocked_launches):
    hands, uia = spotify_hands
    res = hands.execute_action("spotify_play: Alphas")
    assert blocked_launches == [("startfile", "spotify:search:Alphas")]
    uia.click_control.assert_called_once_with(4040, "Play Alphas by Ritviz")
    assert res["success"] is True and res["verified"] is True
    assert res["message"] == "Playing Alphas - Ritviz on Spotify."


def test_spotify_play_strips_on_spotify_and_encodes_query(spotify_hands, blocked_launches):
    hands, uia = spotify_hands
    uia.list_controls.return_value = [{"name": "Play Kesariya by Arijit Singh"}]
    hands.execute_action("spotify_play: Kesariya Arijit on Spotify")
    assert blocked_launches[0] == ("startfile", "spotify:search:Kesariya%20Arijit")


def test_spotify_play_is_honest_when_no_play_button(spotify_hands):
    hands, uia = spotify_hands
    uia.list_controls.return_value = [{"name": "Shuffle"}]
    res = hands.execute_action("spotify_play: Alphas")
    assert res["success"] is False and res.get("searched") is True
    assert "couldn't find a Play button" in res["message"]
    uia.click_control.assert_not_called()


def test_spotify_play_is_honest_when_spotify_not_in_front(spotify_hands):
    hands, uia = spotify_hands
    hands._foreground_launch_identity.return_value = None
    res = hands.execute_action("spotify_play: Alphas")
    assert res["success"] is False
    assert "didn't come to the front" in res["message"]
    uia.click_control.assert_not_called()


def test_spotify_play_unconfirmed_playback_is_reported(spotify_hands):
    hands, uia = spotify_hands
    hands.get_foreground_window_info = lambda: {"success": True, "active_title": "Spotify Premium"}
    res = hands.execute_action("spotify_play: Alphas")
    assert res["success"] is True and res["verified"] is False
    assert "couldn't confirm it started playing" in res["message"]


def test_spotify_requests_never_route_to_youtube_description():
    from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY as R

    assert "Never use it when the user asks for Spotify" in R.get("play_youtube").description
    assert "whenever the user mentions Spotify" in R.get("spotify_play").description
