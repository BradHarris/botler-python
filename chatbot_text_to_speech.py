'''
    *** In The Name Of GOD ***
    author:  AliBinary
    Email: AliGhanbariCs@gmail.com
    GitHub: https://github.com/AliBinary
    created: 07.07.2025 13:49:02
'''


import load_env  # noqa: F401 — load .env before other imports

import time
import threading
import sys
import json
import logging
from pathlib import Path

from openai import APIConnectionError

from llm_engine import LLMEngine
from tts_engine import TTSEngine
from tts_pipeline import PipelinedSpeaker, read_multiline_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class SimpleChatBotTTS:
    def __init__(self, config_path="config.json"):
        self.config_dir = Path(config_path).parent
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        print("Loading LLM config from config.json...")
        self.llm = LLMEngine.from_config(config.get("llm"))
        if self.llm:
            print(f"LLM enabled — {config['llm'].get('base_url', '')}")
        else:
            print("LLM disabled — TTS-only mode (your input will be spoken directly).")

        tts_cfg = config["tts"]
        print(f"Loading TTS model: {tts_cfg.get('model_id', 'ResembleAI/chatterbox-turbo')}")
        self.tts = TTSEngine(tts_cfg, config_dir=self.config_dir)
        self.speaker = PipelinedSpeaker(self.tts, self.tts.sample_rate)
        print("Chatterbox Turbo TTS loaded.")

    def generate_response(self, user_input: str) -> str:
        if not self.llm:
            return user_input
        try:
            return self.llm.generate(user_input)
        except APIConnectionError as e:
            base_url = self.llm.client.base_url
            print(
                f"\n❌ Could not reach LLM at {base_url}\n"
                "   Start LM Studio (or your OpenAI-compatible server) and load a model,\n"
                "   or set \"enabled\": false in the llm section of config.json for TTS-only mode.\n"
                f"   ({e})"
            )
            return ""

    def speak(self, text: str):
        if not text or not text.strip():
            print("Nothing to speak.")
            return
        self.speaker.speak(text)

    def animate_typing(self, stop_event):
        animation = ["|", "/", "-", "\\"]
        idx = 0
        while not stop_event.is_set():
            sys.stdout.write(
                f"Bot is typing... {animation[idx % len(animation)]}\r")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.2)
        sys.stdout.write(" " * 30 + "\r")
        sys.stdout.flush()

    def chat(self):
        if self.llm:
            print("ChatBot with TTS is ready. Type 'exit' to quit.")
            print("Paste multiple lines at once — each line is spoken as a separate batch.")
        else:
            print("TTS-only mode. Type text to hear it spoken. Type 'exit' to quit.")
            print("Paste multiple lines at once — each line is spoken as a separate batch.")
        while True:
            user_input = read_multiline_input()
            if user_input.lower().strip() == "exit":
                break
            if not user_input.strip():
                continue

            bot_response = None
            gen_error = None

            def generate():
                nonlocal bot_response, gen_error
                try:
                    bot_response = self.generate_response(user_input)
                except Exception as e:
                    gen_error = e

            gen_thread = threading.Thread(target=generate)
            stop_event = threading.Event()
            animation_thread = None
            if self.llm:
                animation_thread = threading.Thread(
                    target=self.animate_typing, args=(stop_event,))

            gen_thread.start()
            if animation_thread:
                animation_thread.start()

            gen_thread.join()
            stop_event.set()
            if animation_thread:
                animation_thread.join()

            if gen_error:
                print(f"❌ LLM error: {gen_error}")
                continue

            if not bot_response:
                continue

            if self.llm:
                print("Bot:", bot_response)
            self.speak(bot_response)


if __name__ == "__main__":
    chatbot = SimpleChatBotTTS()
    chatbot.chat()
