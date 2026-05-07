'''
    *** In The Name Of GOD ***
    author:  Your Name
    Forked from: https://github.com/AliBinary/local-ai-voice-chatbot
    created: 2026-05-06
    Using py-cord for full voice support
'''


import asyncio
import json
import logging
import os
import sys
import io
import numpy as np
import scipy.io.wavfile
from pathlib import Path

from dotenv import load_dotenv

import discord
from discord.ext import commands
from discord.sinks import PCMSink
from discord.voice import VoiceClient

from openai import OpenAI
from kokoro import KPipeline

# Webrtcvad and whisper are used for STT pipeline
try:
    import webrtcvad
    import whisper
except ImportError:
    print("webrtcvad and openai-whisper are required for voice input.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("discord-voice-bot")

# Silence noisy loggers
logging.getLogger("discord.gateway").setLevel(logging.WARNING)
logging.getLogger("discord.client").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# STT Engine  (VAD + Whisper)
# ---------------------------------------------------------------------------
class STTEngine:
    """Wraps VAD + Whisper so the Discord bot can transcribe voice."""

    def __init__(self, stt_cfg: dict):
        self.vad = webrtcvad.Vad(2)  # aggressive mode
        self.sample_rate = 16000
        self.frame_duration = 30  # ms
        self.frame_size = int(self.sample_rate * self.frame_duration / 1000)
        self.model = whisper.load_model(stt_cfg["model_id"])
        self.language = stt_cfg.get("language", "en")

    def transcribe(self, audio_bytes: bytes) -> str | None:
        """Transcribe raw int16 PCM audio bytes to text."""
        if len(audio_bytes) == 0:
            return None
        audio_np = (
            np.frombuffer(audio_bytes, dtype="int16")
            .astype("float32") / 32768.0
        )
        result = self.model.transcribe(audio_np, language=self.language)
        text = result["text"].strip()
        return text if text else None

    def convert_48k_to_16k(self, audio_48k: bytes) -> bytes:
        """Downsample from 48kHz to 16kHz by keeping every 3rd sample."""
        pcm = np.frombuffer(audio_48k, dtype=np.int16)
        # Keep every 3rd sample (48000/16000 = 3)
        downsampled = pcm[::3]
        return downsampled.tobytes()


# ---------------------------------------------------------------------------
# LLM Engine
# ---------------------------------------------------------------------------
class LLMEngine:
    """Wrapper around the OpenAI-compatible chat API."""

    def __init__(self, llm_cfg: dict):
        provider = llm_cfg.get("provider", "lmstudio")
        if provider == "lmstudio":
            base_url = llm_cfg.get("base_url", "http://127.0.0.1:1234/v1")
            self.client = OpenAI(base_url=base_url, api_key="not-needed")
        elif provider == "openai":
            self.client = OpenAI(api_key=llm_cfg["api_key"])
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

        self.model = llm_cfg["model_id"]
        self.system_prompt = llm_cfg.get(
            "prompt_behavior",
            "You are a friendly and polite assistant who always replies clearly.",
        )
        self.max_tokens = llm_cfg.get("max_new_tokens", 150)
        self.temperature = llm_cfg.get("temperature", 0.7)
        self.top_p = llm_cfg.get("top_p", 0.9)

    def generate(self, user_input: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stream=False,
        )
        text = response.choices[0].message.content

        # Clean model-specific tags
        text = text.replace("</s>", "").replace("<|end|>", "").strip()
        text = text.split("User:")[0].strip()
        return text


# ---------------------------------------------------------------------------
# TTS Engine
# ---------------------------------------------------------------------------
class TTSEngine:
    """Kokoro TTS that returns 24 kHz PCM bytes ready for Discord."""

    def __init__(self, tts_cfg: dict):
        self.speaker = tts_cfg.get("speaker", "af_heart")
        self.kokoro = KPipeline(lang_code="a")

    def synthesize(self, text: str) -> bytes:
        """Return 24000 Hz mono int16 PCM audio bytes."""
        for result in self.kokoro(text, voice=self.speaker):
            audio_np = (result.audio.numpy() * 32767).astype(np.int16)
            buf = io.BytesIO()
            scipy.io.wavfile.write(buf, rate=24000, data=audio_np)
            buf.seek(0)
            wav_data = buf.read()
            break

        # Extract raw PCM from WAV header (skip first 44 bytes)
        raw_pcm = wav_data[44:]
        # Convert from 24 kHz to 48 kHz (Discord's required sample rate) by
        # duplicating every sample (simple upsampling — good enough).
        pcm = np.frombuffer(raw_pcm, dtype=np.int16)
        upscaled = np.repeat(pcm, 2)
        return upscaled.tobytes()  # 48 kHz, mono, 16-bit, 20 ms frames


# ---------------------------------------------------------------------------
# Discord Voice Bot
# ---------------------------------------------------------------------------
class DiscordVoiceBot(commands.Bot):
    """A Discord bot that joins voice channels and has full voice conversations."""

    def __init__(self, config: dict, intents: discord.Intents):
        super().__init__(
            intents=intents,
            command_prefix="/",
            help_command=None,
        )
        self.config = config
        self.stt = STTEngine(config["stt"])
        self.llm = LLMEngine(config["llm"])
        self.tts = TTSEngine(config["tts"])
        self._active_connections: dict[int, asyncio.Task] = {}
        self._active_channel: discord.VoiceChannel | None = None
        self._lock = asyncio.Lock()

    # ---- events ----------------------------------------------------------

    async def on_ready(self):
        log.info("🤖 Bot is online as %s (ID: %s)", self.user, self.user.id)
        await self._auto_join_voice_channel()

    # ---- slash / prefix commands -----------------------------------------

    @commands.command(name="join", description="Join the voice channel you are in.")
    async def join(self, ctx: commands.Context):
        if not ctx.author.voice or not ctx.author.voice.channel:
            await ctx.reply("You are not in a voice channel.")
            return

        channel = ctx.author.voice.channel
        await self._connect(ctx, channel)

    @commands.command(name="leave", description="Leave the voice channel.")
    async def leave(self, ctx: commands.Context):
        vc = ctx.voice_client
        if not vc:
            await ctx.reply("I am not in a voice channel.")
            return

        await self._disconnect(ctx, vc)
        await vc.disconnect()

    async def _auto_join_voice_channel(self):
        """Auto-join the configured voice channel on startup."""
        channel_id_str = os.environ.get("VOICE_CHANNEL_ID", "")
        if not channel_id_str:
            log.info("No VOICE_CHANNEL_ID set in .env — waiting for /join command.")
            return

        channel_id = int(channel_id_str)
        server_id_str = os.environ.get("DISCORD_SERVER_ID", "")
        if not server_id_str:
            log.warning("DISCORD_SERVER_ID not set — cannot auto-join.")
            return
        server_id = int(server_id_str)

        guild = self.get_guild(server_id)
        if not guild:
            log.error(
                "❌ Could not find guild (ID: %s). "
                "Is the bot in this server? Check DISCORD_SERVER_ID in .env.",
                server_id,
            )
            return

        channel = discord.utils.get(guild.voice_channels, id=channel_id)
        if not channel:
            log.error(
                "❌ Could not find voice channel (ID: %s) in guild '%s'. "
                "Check VOICE_CHANNEL_ID and DISCORD_SERVER_ID in .env.",
                channel_id,
                guild.name,
            )
            return

        log.info("🔊 Auto-joining voice channel '%s' (ID: %s)", channel.name, channel.id)
        try:
            vc = await channel.connect(cls=VoiceClient)
        except Exception as e:
            log.error("❌ Failed to join voice channel: %s", e)
            return

        # Track the voice client
        self.voice_client = vc
        self._active_channel = channel

        # Start the voice loop for this connection
        task = asyncio.create_task(self._voice_loop_auto(channel, vc))
        self._active_connections[channel_id] = task
        log.info("✅ Connected and listening.")

    async def _voice_loop_auto(self, channel: discord.VoiceChannel, vc: VoiceClient):
        """Voice loop for auto-join (no context.reply available)."""
        try:
            while True:
                # Listen and transcribe
                user_input = await self._listen_and_transcribe(vc, channel)
                if not user_input:
                    continue

                if user_input.lower().strip() == "exit":
                    log.info("Exit detected, disconnecting.")
                    await self._safe_speak(channel, "👋 Goodbye!")
                    await vc.disconnect()
                    break

                log.info("🗣️ %s", user_input)

                # LLM
                bot_response = self.llm.generate(user_input)
                log.info("💬 %s", bot_response)

                # TTS → send back to voice channel
                await self._speak_to_channel(vc, bot_response)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.error("Voice loop error: %s", e, exc_info=True)

    async def _listen_and_transcribe(self, vc: VoiceClient, channel: discord.VoiceChannel) -> str:
        """Use py-cord's start_recording to capture voice and return transcribed text."""
        # Create a PCMSink to capture audio
        sink = PCMSink()

        # Create a future to get the result back from the callback thread
        loop = asyncio.get_event_loop()
        result_future = loop.create_future()

        def on_recording_stopped(sink_obj, *args):
            try:
                # Get all audio data from users who spoke
                all_audio = sink_obj.get_all_audio()
                if not all_audio:
                    result_future.set_result("")
                    return

                # Combine audio from all users
                combined_audio = b""
                for audio_data in all_audio:
                    audio_data.seek(0)  # Reset to beginning
                    combined_audio += audio_data.read()

                if not combined_audio:
                    result_future.set_result("")
                    return

                # Convert from 48kHz to 16kHz for Whisper
                audio_16k = self.stt.convert_48k_to_16k(combined_audio)

                # Transcribe
                text = self.stt.transcribe(audio_16k)
                result_future.set_result(text if text else "")

            except Exception as e:
                log.error("Error in recording callback: %s", e)
                result_future.set_result("")

        # Start recording (blocks until recording stops)
        log.info("🎤 Starting recording on voice channel '%s'...", channel.name)
        vc.start_recording(sink, on_recording_stopped)

        # Wait for the callback to set the result
        text = await result_future

        # Stop recording to ensure cleanup
        vc.stop_recording()

        return text

    # ---- internal --------------------------------------------------------

    async def _connect(self, ctx: commands.Context, channel: discord.VoiceChannel):
        async with self._lock:
            if channel.id in self._active_connections:
                await ctx.reply("I am already in this voice channel.")
                return

            await ctx.reply(f"🔊 Joining **{channel}** …")
            vc = await channel.connect(cls=VoiceClient)
            self._active_channel = channel
            task = asyncio.create_task(self._voice_loop(ctx, vc, channel))
            self._active_connections[channel.id] = task

    async def _disconnect(self, ctx: commands.Context, vc: VoiceClient):
        async with self._lock:
            to_remove = [
                ch_id for ch_id, task in self._active_connections.items()
                if not task.done()
            ]
            for ch_id in to_remove:
                task = self._active_connections.pop(ch_id)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            self._active_channel = None

    async def _voice_loop(self, ctx: commands.Context, vc: VoiceClient, channel: discord.VoiceChannel):
        """Main loop: listen → transcribe → LLM → speak → repeat."""
        try:
            while True:
                # Listen and transcribe
                user_input = await self._listen_and_transcribe(vc, channel)
                if not user_input:
                    continue

                # Skip if user said "exit"
                if user_input.lower().strip() == "exit":
                    log.info("Exit detected, disconnecting.")
                    await self._safe_speak(channel, "👋 Goodbye!")
                    await vc.disconnect()
                    break

                log.info("🗣️ %s", user_input)
                await ctx.reply("🤔 *thinking…*")

                # LLM
                bot_response = self.llm.generate(user_input)
                log.info("💬 %s", bot_response)

                # TTS → send back to voice channel
                await self._speak_to_channel(vc, bot_response)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.error("Voice loop error: %s", e, exc_info=True)

    async def _safe_speak(self, channel: discord.VoiceChannel, text: str):
        """Speak text to a voice channel without a context."""
        guild = self.get_guild(channel.guild.id)
        if not guild:
            return
        vc = discord.utils.get(guild.voice_clients, channel=channel)
        if not vc or not vc.is_connected():
            return
        await self._speak_to_channel(vc, text)

    async def _speak_to_channel(self, vc: VoiceClient, text: str):
        """Speak text to the voice channel in small audio chunks."""
        pcm_bytes = self.tts.synthesize(text)
        if not pcm_bytes:
            return

        # Discord expects 48 kHz, 1-channel, 16-bit PCM audio.
        # We deliver 20 ms frames (1920 bytes at 48 kHz).
        frame_size = 48_000 * 2 // 50  # 20 ms @ 48 kHz = 1920 bytes
        pcm_np = np.frombuffer(pcm_bytes, dtype=np.int16)

        # Discord voice expects a PCM source that yields bytes.
        # We create a custom AudioSource.
        source = VoicePCMSource(pcm_np, frame_size)
        vc.play(source, after=lambda e: log.debug("Playback done: %s", e))

        # Wait for playback to finish
        while not source.is_done():
            await asyncio.sleep(0.05)

        log.info("✅ Finished speaking.")


# ---------------------------------------------------------------------------
# Voice PCM Source
# ---------------------------------------------------------------------------
class VoicePCMSource(discord.AudioSource):
    """Plays raw PCM data through a Discord voice connection."""

    def __init__(self, pcm: np.ndarray, frame_size: int = 1920):
        self._pcm = pcm
        self._frame_size = frame_size
        self._offset = 0
        self._done = False

    def is_done(self) -> bool:
        return self._done

    def read(self) -> bytes:
        if self._done:
            return b""

        end = self._offset + self._frame_size
        chunk = self._pcm[self._offset:end].tobytes()
        self._offset = end

        if self._offset >= len(self._pcm):
            self._done = True

        return chunk


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # Load .env
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=True)
        log.info("✅ Loaded .env")
    else:
        log.warning("⚠️  .env file not found at %s", env_path)

    # Load config
    config_path = Path(__file__).parent / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        log.warning("⚠️  config.json not found — using defaults")
        config = {"llm": {}, "tts": {}, "stt": {}}

    # Discord bot token (from .env)
    token = os.environ.get("DISCORD_BOT_TOKEN", "")
    if not token:
        print("❌ No Discord bot token found.")
        print("   Set DISCORD_BOT_TOKEN in .env")
        sys.exit(1)

    # Set up intents — need voice state + message content + guilds
    intents = discord.Intents.default()
    intents.voice_states = True
    intents.message_content = True
    intents.guilds = True

    bot = DiscordVoiceBot(config, intents)

    # Run the bot
    bot.run(token)


if __name__ == "__main__":
    main()
