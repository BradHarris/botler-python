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
from openai import OpenAI


class SimpleChatBot:
    def __init__(self, config_path="config.json"):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        print("Loading LLM config from config.json...")
        self.llm_config = config["llm"]

        provider = self.llm_config.get("provider", "lmstudio")
        print(f"LLM provider: {provider}")

        if provider == "lmstudio":
            base_url = self.llm_config.get("base_url", "http://127.0.0.1:1234/v1")
            self.client = OpenAI(
                base_url=base_url,
                api_key="not-needed"  # LMStudio doesn't require an API key
            )
            self.model = self.llm_config["model_id"]
            print(f"Connected to LMStudio at {base_url}")
            print(f"Model: {self.model}")
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

        print("LLM settings:", {
              k: v for k, v in self.llm_config.items() if k not in ("model_id", "provider", "base_url")})

    def generate_prompt(self, user_input):
        prompt = f"User: {user_input}\nAssistant:"
        return prompt

    def generate_response(self, user_input):
        system_prompt = self.llm_config.get("prompt_behavior",
                                            "You are a friendly and polite assistant who always replies clearly.")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.llm_config.get("max_new_tokens", 150),
            temperature=self.llm_config.get("temperature", 0.7),
            top_p=self.llm_config.get("top_p", 0.9),
            stream=False
        )
        bot_response = response.choices[0].message.content

        # Clean unwanted tags
        bot_response = bot_response.replace(
            "</think>", "").replace("<think>", "").strip()
        bot_response = bot_response.split("User:")[0].strip()

        return bot_response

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
                target=animate_typing, args=(stop_event,))

            gen_thread.start()
            animation_thread.start()

            gen_thread.join()
            stop_event.set()
            animation_thread.join()

            print("Bot:", bot_response)


if __name__ == "__main__":
    chatbot = SimpleChatBot()
    chatbot.chat()
