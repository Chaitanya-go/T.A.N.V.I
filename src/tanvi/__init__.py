"""T.A.N.V.I. — Technological Autonomous Neural Virtual Intelligence.

Package layout (dependencies point downward only):

    agent/       turn engine, LLM client, permissions, prompts, speech streaming
    safety/      SafetyJudge (uses action metadata) and policy constants (leaf)
    actions/     action registry + desktop "hands" (apps, files, input, messaging, system)
    voice/       speech-to-text, text-to-speech, hotkey, wake word
    perception/  screen capture, local vision grounding, Windows UI Automation
    knowledge/   vector memory, web search
    ui/          HUD overlay
    utils/       config, logging
"""
