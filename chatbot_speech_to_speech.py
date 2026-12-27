'''
    *** In The Name Of GOD ***
    author:  AliBinary
    Email: AliGhanbariCs@gmail.com
    GitHub: https://github.com/AliBinary
    created: 07.07.2025 19:14:24
'''


import load_env  # noqa: F401 — load .env before other imports

import time
import threading
import sys
import json
import logging
from pathlib import Path

import sounddevice as sd
import webrtcvad
import whisper
import queue

from llm_engine import LLMEngine
from tts_engine import TTSEngine
from tts_pipeline import PipelinedSpeaker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class ChatBotSpeech:
    def __init__(self, config_path="config.json"):
        self.config_dir = Path(config_path).parent
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.llm = LLMEngine.from_config(self.config.get("llm"))
        if not self.llm:
            print("❌ LLM is not configured. Set llm.base_url in config.json.")
            sys.exit(1)

        tts_cfg = self.config["tts"]
        print(f"Loading TTS model: {tts_cfg.get('model_id', 'ResembleAI/chatterbox-turbo')}")
        self.tts = TTSEngine(tts_cfg, config_dir=self.config_dir)
        self.speaker = PipelinedSpeaker(self.tts, self.tts.sample_rate)
        print("Chatterbox Turbo TTS loaded.")

        stt_cfg = self.config["stt"]
        print(f"Loading STT model: {stt_cfg['model_id']}")
        self.whisper_model = whisper.load_model(stt_cfg["model_id"])
        self.stt_language = stt_cfg.get("language", "en")

        self.vad = webrtcvad.Vad(2)
        self.sample_rate = 16000
        self.frame_duration = 30  # milliseconds
        self.frame_size = int(self.sample_rate * self.frame_duration / 1000)
        self.audio_queue = queue.Queue()

    def generate_response(self, user_input):
        return self.llm.generate(user_input)

    def speak(self, text):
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

    def is_speech(self, data):
        return self.vad.is_speech(data, self.sample_rate)

    def record_audio(self):
        print("🎤 Listening... Speak now.")
        buffer = bytes()
        silence_duration = 0
        speaking = False

        def callback(indata, frames, time_info, status):
            if status:
                print(status, file=sys.stderr)
            self.audio_queue.put(bytes(indata))

        with sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_size,
            dtype="int16",
            channels=1,
            callback=callback,
        ):
            while True:
                frame = self.audio_queue.get()
                if self.is_speech(frame):
                    buffer += frame
                    silence_duration = 0
                    speaking = True
                else:
                    if speaking:
                        silence_duration += self.frame_duration
                        if silence_duration > 800:
                            break
            return buffer

    def transcribe(self, audio_bytes):
        audio_np = np.frombuffer(
            audio_bytes, dtype="int16").astype("float32") / 32768.0
        result = self.whisper_model.transcribe(
            audio_np, language=self.stt_language)
        return result["text"].strip()

    def handle_input(self, user_input):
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

        return bot_response

    def chat(self):
        print("🟢 Full Voice ChatBot is ready. Listening on microphone.")
        print("   Say 'exit' to stop.\n")
        while True:
            audio_bytes = self.record_audio()
            user_input = self.transcribe(audio_bytes)
            if not user_input:
                print("Didn't catch that. Please try again.")
                continue

            if user_input.lower().strip() == "exit":
                print("Goodbye!")
                break

            print("You:", user_input)
            response = self.handle_input(user_input)
            print("Bot:", response)
            self.speak(response)


if __name__ == "__main__":
    chatbot = ChatBotSpeech()
    chatbot.chat()
