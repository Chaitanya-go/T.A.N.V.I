import os
import sys
import pytest
import yaml

pytestmark = pytest.mark.live

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.agent.llm import LLMClient
from tanvi.perception.vision import ScreenVision


def run_live_vision_check():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vision = ScreenVision()
    queries = [
        "Can you look at my screen and tell me what this is?",
        "What's on my screen right now?",
        "Look at this code and find the bug",
        "What is the weather today?",
    ]

    print("--- Testing Vision Intent Regex ---")
    for q in queries:
        matched = vision.is_visual_request(q)
        print(f"'{q}' -> is_visual: {matched}")

    print("\n--- Testing Screen Capture ---")
    img_bytes = vision.capture_screen()
    print(f"Captured screen bytes: {len(img_bytes)/1024:.1f} KB")

    print("\n--- Testing End-to-End Multimodal Vision Streaming ---")
    llm = LLMClient(
        model_name=cfg["llm"]["model"],
        system_prompt=cfg["llm"]["system_prompt"],
        api_key=cfg["llm"]["api_key"],
    )

    response_text = ""
    for tok in llm.chat_stream("Briefly describe what is currently open on my screen in 1 or 2 spoken sentences.", image_bytes=img_bytes):
        response_text += tok
    print("\nTANVI Vision Spoken Response:")
    print(response_text)


if __name__ == "__main__":
    run_live_vision_check()
