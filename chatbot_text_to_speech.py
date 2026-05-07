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
import io
import numpy as np
import scipy.io.wavfile
from openai import OpenAI
from kokoro import KPipeline


class SimpleChatBotTTS:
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
                api_key="not-needed"
            )
            self.model = self.llm_config["model_id"]
            print(f"Connected to LMStudio at {base_url}")
            print(f"Model: {self.model}")
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

        print("LLM settings:", {
              k: v for k, v in self.llm_config.items() if k not in ("model_id", "provider", "base_url")})

        # Load TTS (Kokoro)
        tts_cfg = config["tts"]
        print(f"Loading TTS model: {tts_cfg['model_id']} with speaker '{tts_cfg.get('speaker', 'af_heart')}'")
        self.speaker = tts_cfg.get("speaker", "af_heart")
        self.kokoro_pipeline = KPipeline(lang_code="a")
        self.audio_playback = None
        print("Kokoro TTS loaded (model will download on first use)")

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

    def speak(self, text):
        if self.audio_playback and self.audio_playback.is_playing():
            self.audio_playback.stop()
        # Kokoro returns audio as a torch tensor; convert to WAV bytes for playback
        for result in self.kokoro_pipeline(text, voice=self.speaker):
            audio_tensor = result.audio
            # Convert float32 tensor to int16 WAV
            audio_np = (audio_tensor.numpy() * 32767).astype(np.int16)
            wav_buf = io.BytesIO()
            scipy.io.wavfile.write(wav_buf, rate=24000, data=audio_np)
            wav_buf.seek(0)
            audio = AudioSegment.from_file(wav_buf, format="wav")
            break
        self.audio_playback = _play_with_simpleaudio(audio)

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
        print("Simple ChatBot with TTS is ready. Type 'exit' to quit.")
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
            self.speak(bot_response)


if __name__ == "__main__":
    chatbot = SimpleChatBotTTS()
    chatbot.chat()
