'''
    *** In The Name Of GOD ***
    author:  AliBinary
    Email: AliGhanbariCs@gmail.com
    GitHub: https://github.com/AliBinary
    created: 07.07.2025 19:14:24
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
from pydub import AudioSegment
from pydub.playback import _play_with_simpleaudio
from io import BytesIO
import sounddevice as sd
import webrtcvad
import whisper
import queue


class ChatBotSpeech:
    def __init__(self, config_path="config.json"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        # Load LLM from LMStudio
        llm_cfg = self.config["llm"]
        provider = llm_cfg.get("provider", "lmstudio")
        print(f"LLM provider: {provider}")

        if provider == "lmstudio":
            base_url = llm_cfg.get("base_url", "http://127.0.0.1:1234/v1")
            self.client = OpenAI(
                base_url=base_url,
                api_key="not-needed"
            )
            self.model = llm_cfg["model_id"]
            print(f"Connected to LMStudio at {base_url}")
            print(f"Model: {self.model}")
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

        print(f"LLM settings: { {k: v for k, v in llm_cfg.items() if k not in ('model_id', 'provider', 'base_url')} }")
        self.llm_config = llm_cfg

        # Load TTS (Kokoro)
        tts_cfg = self.config["tts"]
        print(f"Loading TTS model: {tts_cfg['model_id']} with speaker '{tts_cfg.get('speaker', 'af_heart')}'")
        self.speaker = tts_cfg.get("speaker", "af_heart")
        self.kokoro_pipeline = KPipeline(lang_code="a")
        self.audio_playback = None
        print("Kokoro TTS loaded (model will download on first use)")

        # Load STT (Whisper)
        stt_cfg = self.config["stt"]
        print(f"Loading STT model: {stt_cfg['model_id']}")
        self.whisper_model = whisper.load_model(stt_cfg["model_id"])
        self.stt_language = stt_cfg.get("language", "en")

        # Setup VAD
        self.vad = webrtcvad.Vad(2)
        self.sample_rate = 16000
        self.frame_duration = 30  # milliseconds
        self.frame_size = int(self.sample_rate * self.frame_duration / 1000)
        self.audio_queue = queue.Queue()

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
            # Always listen on microphone
            audio_bytes = self.record_audio()
            user_input = self.transcribe(audio_bytes)
            if not user_input:
                print("Didn't catch that. Please try again.")
                continue

            # Check for exit command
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
