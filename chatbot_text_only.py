'''
    *** In The Name Of GOD ***
    author:  AliBinary
    Email: AliGhanbariCs@gmail.com
    GitHub: https://github.com/AliBinary
    created: 07.07.2025 13:49:02
'''


import time
import threading
import sys
import json
from pathlib import Path

from llm_engine import LLMEngine


class SimpleChatBot:
    def __init__(self, config_path="config.json"):
        config_dir = Path(config_path).parent
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        print("Loading LLM config from config.json...")
        self.llm = LLMEngine.from_config(config.get("llm"))
        if not self.llm:
            print("❌ LLM is not configured. Set llm.base_url in config.json.")
            sys.exit(1)

    def generate_response(self, user_input):
        return self.llm.generate(user_input)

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
        print("Simple ChatBot is ready. Type 'exit' to quit.")
        while True:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                break

            bot_response = None

            def generate():
                nonlocal bot_response
                bot_response = self.generate_response(user_input)

            gen_thread = threading.Thread(target=generate)
            stop_event = threading.Event()
            animation_thread = threading.Thread(
                target=self.animate_typing, args=(stop_event,))

            gen_thread.start()
            animation_thread.start()

            gen_thread.join()
            stop_event.set()
            animation_thread.join()

            print("Bot:", bot_response)


if __name__ == "__main__":
    chatbot = SimpleChatBot()
    chatbot.chat()
