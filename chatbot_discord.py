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
from pathlib import Path

import load_env  # noqa: F401 — load .env before other imports

from aiohttp import web
import numpy as np

import discord
from discord.ext import commands
from discord.voice import VoiceClient

from llm_engine import LLMEngine
from tts_engine import TTSEngine
from tts_pipeline import speak_pipelined_async

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("discord-voice-bot")

logging.getLogger("discord.gateway").setLevel(logging.WARNING)
logging.getLogger("discord.client").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)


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
# Discord Voice Bot
# ---------------------------------------------------------------------------
class DiscordVoiceBot(commands.Bot):
    """Discord bot that speaks on command via TTS (Discord commands + HTTP API)."""

    def __init__(self, config: dict, config_dir: Path, intents: discord.Intents):
        super().__init__(
            intents=intents,
            command_prefix="/",
            help_command=None,
        )
        self.config = config
        self.config_dir = config_dir
        self.llm = LLMEngine.from_config(config.get("llm"))
        self.tts = TTSEngine(config["tts"], config_dir=config_dir)
        self.discord_cfg = config.get("discord", {})
        self._active_channel: discord.VoiceChannel | None = None
        self._speech_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._speech_worker: asyncio.Task | None = None
        self._http_runner: web.AppRunner | None = None

    # ---- events ----------------------------------------------------------

    async def on_ready(self):
        log.info("🤖 Bot is online as %s (ID: %s)", self.user, self.user.id)
        self._speech_worker = asyncio.create_task(self._speech_worker_loop())
        await self._start_http_server()
        await self._auto_join_voice_channel()

    async def close(self):
        if self._speech_worker:
            await self._speech_queue.put(None)
            try:
                await self._speech_worker
            except asyncio.CancelledError:
                pass
        if self._http_runner:
            await self._http_runner.cleanup()
        self.tts.shutdown()
        await super().close()

    # ---- slash / prefix commands -----------------------------------------

    @commands.command(name="join", description="Join the voice channel you are in.")
    async def join(self, ctx: commands.Context):
        if not ctx.author.voice or not ctx.author.voice.channel:
            await ctx.reply("You are not in a voice channel.")
            return

        channel = ctx.author.voice.channel
        await self._connect(channel)
        await ctx.reply(f"🔊 Joined **{channel}** — use `/say` or `/ask` to speak.")

    @commands.command(name="leave", description="Leave the voice channel.")
    async def leave(self, ctx: commands.Context):
        vc = self._get_voice_client()
        if not vc:
            await ctx.reply("I am not in a voice channel.")
            return

        await self._disconnect()
        await vc.disconnect()
        await ctx.reply("👋 Left the voice channel.")

    @commands.command(name="say", description="Speak text in the connected voice channel.")
    async def say(self, ctx: commands.Context, *, text: str):
        if not text.strip():
            await ctx.reply("Usage: `/say <text>`")
            return

        try:
            await self.enqueue_speech(text.strip())
            await ctx.reply(f"🔊 Queued: {text[:200]}")
        except RuntimeError as e:
            await ctx.reply(str(e))

    @commands.command(name="ask", description="Ask the LLM and speak the response.")
    async def ask(self, ctx: commands.Context, *, prompt: str):
        if not prompt.strip():
            await ctx.reply("Usage: `/ask <prompt>`")
            return

        if not self.llm:
            await ctx.reply("LLM is not configured. Set llm.base_url in config.json.")
            return

        await ctx.reply("🤔 *thinking…*")
        try:
            response = await asyncio.to_thread(self.llm.generate, prompt.strip())
            log.info("💬 %s", response)
            await self.enqueue_speech(response)
            await ctx.reply(f"💬 {response[:500]}")
        except RuntimeError as e:
            await ctx.reply(str(e))

    @commands.command(name="status", description="Show bot status.")
    async def status(self, ctx: commands.Context):
        vc = self._get_voice_client()
        connected = vc is not None and vc.is_connected()
        channel_name = self._active_channel.name if self._active_channel else "none"
        llm_status = "enabled" if self.llm else "disabled"
        queue_size = self._speech_queue.qsize()
        await ctx.reply(
            f"Voice: {'connected' if connected else 'disconnected'} "
            f"(channel: {channel_name})\n"
            f"LLM: {llm_status}\n"
            f"Speech queue: {queue_size}"
        )

    # ---- speech queue ----------------------------------------------------

    def _get_voice_client(self) -> VoiceClient | None:
        if self._active_channel:
            guild = self.get_guild(self._active_channel.guild.id)
            if guild:
                return discord.utils.get(guild.voice_clients, channel=self._active_channel)
        for guild in self.guilds:
            if guild.voice_client and guild.voice_client.is_connected():
                return guild.voice_client
        return None

    async def enqueue_speech(self, text: str):
        vc = self._get_voice_client()
        if not vc or not vc.is_connected():
            raise RuntimeError("Not connected to a voice channel. Use `/join` first.")
        await self._speech_queue.put(text)

    async def _speech_worker_loop(self):
        while True:
            text = await self._speech_queue.get()
            if text is None:
                break
            try:
                vc = self._get_voice_client()
                if vc and vc.is_connected():
                    await self._speak_to_channel(vc, text)
            except Exception as e:
                log.error("Speech worker error: %s", e, exc_info=True)
            finally:
                self._speech_queue.task_done()

    async def _play_pcm_batch(self, vc: VoiceClient, pcm_bytes: bytes):
        """Play one batch of PCM audio through the voice channel."""
        if not pcm_bytes:
            return

        frame_size = 48_000 * 2 // 50  # 20 ms @ 48 kHz
        pcm_np = np.frombuffer(pcm_bytes, dtype=np.int16)

        source = VoicePCMSource(pcm_np, frame_size)
        vc.play(source, after=lambda e: log.debug("Playback done: %s", e))

        while not source.is_done():
            await asyncio.sleep(0.05)

    async def _speak_to_channel(self, vc: VoiceClient, text: str):
        """Speak text line-by-line with pipelined synthesis."""

        async def play_batch(pcm: bytes):
            await self._play_pcm_batch(vc, pcm)

        await speak_pipelined_async(self.tts, text, 48000, play_batch)
        log.info("✅ Finished speaking.")

    # ---- HTTP API --------------------------------------------------------

    def _check_api_auth(self, request: web.Request) -> bool:
        api_key = self.discord_cfg.get("http_api_key", "")
        if not api_key:
            return True
        auth = request.headers.get("Authorization", "")
        return auth == f"Bearer {api_key}"

    async def _http_health(self, request: web.Request) -> web.Response:
        if not self._check_api_auth(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        vc = self._get_voice_client()
        return web.json_response({
            "status": "ok",
            "voice_connected": vc is not None and vc.is_connected(),
            "llm_enabled": self.llm is not None,
        })

    async def _http_speak(self, request: web.Request) -> web.Response:
        if not self._check_api_auth(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid JSON"}, status=400)

        text = body.get("text", "").strip()
        if not text:
            return web.json_response({"error": "text is required"}, status=400)

        try:
            await self.enqueue_speech(text)
        except RuntimeError:
            return web.json_response(
                {"error": "not connected to a voice channel"},
                status=409,
            )

        return web.json_response({"status": "queued", "text": text})

    async def _http_ask(self, request: web.Request) -> web.Response:
        if not self._check_api_auth(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        if not self.llm:
            return web.json_response({"error": "LLM not configured"}, status=503)

        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid JSON"}, status=400)

        prompt = body.get("prompt", "").strip()
        if not prompt:
            return web.json_response({"error": "prompt is required"}, status=400)

        try:
            response = await asyncio.to_thread(self.llm.generate, prompt)
            await self.enqueue_speech(response)
        except RuntimeError:
            return web.json_response(
                {"error": "not connected to a voice channel"},
                status=409,
            )

        return web.json_response({"status": "queued", "response": response})

    async def _start_http_server(self):
        host = self.discord_cfg.get("http_host", "127.0.0.1")
        port = int(self.discord_cfg.get("http_port", 8765))

        app = web.Application()
        app.router.add_get("/health", self._http_health)
        app.router.add_post("/speak", self._http_speak)
        app.router.add_post("/ask", self._http_ask)

        self._http_runner = web.AppRunner(app)
        await self._http_runner.setup()
        site = web.TCPSite(self._http_runner, host, port)
        await site.start()
        log.info("🌐 HTTP API listening on http://%s:%s", host, port)

    # ---- voice connection ------------------------------------------------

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
            await self._connect(channel)
            log.info("✅ Connected and ready for commands.")
        except Exception as e:
            log.error("❌ Failed to join voice channel: %s", e)

    async def _connect(self, channel: discord.VoiceChannel):
        vc = self._get_voice_client()
        if vc and vc.is_connected() and self._active_channel == channel:
            return

        if vc and vc.is_connected():
            await vc.move_to(channel)
        else:
            await channel.connect(cls=VoiceClient)

        self._active_channel = channel

    async def _disconnect(self):
        self._active_channel = None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    config_dir = Path(__file__).parent

    if load_env.ENV_LOADED_FROM and load_env.ENV_LOADED_FROM.is_file():
        log.info("✅ Loaded .env from %s", load_env.ENV_LOADED_FROM)
    else:
        log.warning("⚠️  .env file not found at %s", config_dir / ".env")

    config_path = config_dir / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        log.warning("⚠️  config.json not found — using defaults")
        config = {"tts": {}, "discord": {}}

    token = os.environ.get("DISCORD_BOT_TOKEN", "")
    if not token:
        print("❌ No Discord bot token found.")
        print("   Set DISCORD_BOT_TOKEN in .env")
        sys.exit(1)

    intents = discord.Intents.default()
    intents.voice_states = True
    intents.message_content = True
    intents.guilds = True

    bot = DiscordVoiceBot(config, config_dir, intents)
    bot.run(token)


if __name__ == "__main__":
    main()
