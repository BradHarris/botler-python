# 🧠 Local Voice ChatBot with LLM + Whisper + TTS

A personal and fully-local chatbot with both **text** and **voice interaction**, designed to run entirely offline — no internet, no API keys, no cloud access required. 🛡️

Unlike typical chatbot solutions that rely on external servers or APIs, this project is built with **privacy**, **speed**, and **customizability** in mind.

---

## 🎯 Project Purpose

Over the past months, I've explored many open-source and commercial **Local AI Chatbot** projects, analyzing trade-offs between performance, accuracy, and system resources. The goal of this project was to:

- 🧠 Use the **most efficient and lightweight LLM** available for text generation  
- 🔊 Integrate a **natural-sounding, fast Text-to-Speech** (TTS) model with voice cloning  
- 🎙️ Add **speech input** support using small but powerful STT models  
- 💻 Run 100% locally — great for offline assistants, personal use, or edge devices  
- 🧩 Provide clean, modular Python code to expand or modify with ease

After testing many models and options, I selected the following:

- **LLM**: [`DeepSeek-R1-Distill-Qwen-1.5B`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) — a highly optimized instruction-tuned model, fast and accurate even on consumer GPUs.
- **TTS**: [`Chatterbox-Turbo`](https://huggingface.co/ResembleAI/chatterbox-turbo) — zero-shot voice cloning from a reference WAV or OGG clip.
- **STT**: [`Whisper-tiny`](https://huggingface.co/openai/whisper-tiny) — small and surprisingly accurate for transcribing English speech.

---

## ✨ Cool Features

- ✅ **Prompt customization**: define assistant tone/behavior with a simple string
- ✅ **Voice cloning**: replicate any voice from a ~10 second reference WAV or OGG file
- ✅ **Typing animation**: bot simulates thinking with a "typing..." animation
- ✅ **Streaming voice playback**: no `.wav` files saved, audio plays in realtime
- ✅ **VAD support**: automatically detects when the user has stopped speaking (local CLI)
- ✅ **Chat history**: short-term memory with logging to `chatlog.txt`
- ✅ **Modular config**: all models and settings live in `config.json` for easy tweaks
- ✅ **Discord command-driven TTS**: speak on demand via `/say` or HTTP API
- ✅ **Optional LLM**: Discord bot works as TTS-only when no LLM endpoint is configured
- ✅ **100% offline**: you can even disconnect Wi-Fi and everything will work 🚫🌐

This project is ideal for:
- 🧑‍💻 Developers who want to build or prototype voice assistants
- 🧘‍♂️ Privacy-conscious users who don’t want to send data to OpenAI/Gemini/etc
- 📚 Learners who want to understand local LLM + TTS + STT integration in Python

---

Ready to dive in? 🤖 Just pick the version that fits your needs and get chatting!

---

## 🧩 Versions

| Version | File | Description |
|---------|------|-------------|
| ✅ Basic | `chatbot_text_only.py` | Text-only input and output |
| ✅ Intermediate | `chatbot_text_to_speech.py` | Text input with spoken responses |
| ✅ Advanced | `chatbot_speech_to_speech.py` | Full voice interaction (Whisper + TTS) |
| ✅ Discord | `chatbot_discord.py` | Discord TTS bot — speaks on command via Discord or HTTP |
| ✅ Export | `tts_export.py` | Batch text-to-WAV export (splits on blank lines between paragraphs) |

---

## 📦 Requirements

- Python 3.10+ (3.11 recommended for Chatterbox)
- Anaconda (recommended)
- CUDA 11.8+ for GPU acceleration (optional but recommended for TTS)
- ~6 GB VRAM minimum for Chatterbox Turbo on GPU
- ffmpeg for audio playback in TTS (managed via mise in this project)

---

## ⚙️ Installation

### Option A: mise (recommended)

This project includes a [`mise.toml`](mise.toml) that pins Python 3.11 and auto-creates a `.venv` in the project directory.

```bash
cd botler-python
mise install          # install Python 3.11
mise trust            # if prompted, trust this project's config
cd .                  # re-enter dir so mise activates .venv (or: eval "$(mise activate zsh)")

# Install deps for the variant you want:
mise run setup-text     # text-only
mise run setup-tts      # text-to-speech
mise run setup-stt      # speech-to-speech
mise run setup-discord  # Discord bot
```

Run a CLI bot:

```bash
mise run text    # chatbot_text_only.py
mise run tts     # chatbot_text_to_speech.py
mise run stt     # chatbot_speech_to_speech.py
mise run discord # chatbot_discord.py
mise run export  # tts_export.py — text file to WAV
```

Make sure mise is activated in your shell (`eval "$(mise activate zsh)"` in `~/.zshrc`).

### Option B: conda

```bash
conda create -n voicebot python=3.11
conda activate voicebot
pip install -r requirements_text_to_speech.txt
```

Place a reference voice file at `voices/reference.wav` or `voices/reference.ogg` (or update `tts.voice_prompt` in `config.json`). A clean ~10 second clip works best for voice cloning.

### Secrets (`.env`)

Copy the example file and add your tokens locally — `.env` is gitignored and never committed:

```bash
cp .env.example .env
```

| Variable | Used for |
|----------|----------|
| `HF_TOKEN` | Hugging Face model downloads (Chatterbox, etc.) |
| `DISCORD_BOT_TOKEN` | Discord bot only |
| `DISCORD_SERVER_ID` | Discord bot only |
| `VOICE_CHANNEL_ID` | Discord bot auto-join |

`huggingface_hub` reads `HF_TOKEN` automatically once it is in the environment. Shell exports take precedence over `.env` if both are set.

---

## 📁 Project Structure

```
project/
├── chatbot_text_only.py             # Text-only chatbot
├── chatbot_text_to_speech.py        # Text input with speech output
├── chatbot_speech_to_speech.py      # Full voice-based chatbot
├── chatbot_discord.py               # Discord TTS bot (command-driven)
├── tts_export.py                    # Batch text-to-WAV export CLI
├── tts_engine.py                    # Shared Chatterbox Turbo TTS engine
├── llm_engine.py                    # Shared optional LLM engine
├── config.json                      # Model configuration
├── voices/                          # Reference audio files for voice cloning (WAV/OGG)
├── requirements_*.txt               # Dependency files per version
└── chatlog.txt                      # Conversation logs
```

---

## 🧠 Used Models

- **LLM**: [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) (or any OpenAI-compatible endpoint)
- **TTS**: [Chatterbox-Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) (voice cloning from reference WAV)
- **STT**: [Whisper-Tiny](https://huggingface.co/openai/whisper-tiny)

---

## 🛠 Configuration

The `config.json` file holds all model settings. Example:

```json
{
  "llm": {
    "enabled": true,
    "provider": "lmstudio",
    "base_url": "http://127.0.0.1:1234/v1",
    "model_id": "dobby-mini-unhinged-llama-3.1-8b_gguf",
    "temperature": 0.7,
    "top_p": 0.9,
    "max_new_tokens": 150,
    "prompt_behavior": "You are a friendly and polite assistant who always replies clearly."
  },
  "tts": {
    "model_variant": "standard",
    "model_id": "ResembleAI/chatterbox",
    "voice_prompt": "voices/reference.wav",
    "device": "auto",
    "exaggeration": 0.5,
    "cfg_weight": 0.5
  },
  "stt": {
    "model_id": "tiny",
    "language": "en",
    "energy_threshold": 300,
    "pause_threshold": 0.8
  },
  "discord": {
    "http_host": "127.0.0.1",
    "http_port": 8765,
    "http_api_key": ""
  }
}
```

### TTS-only Discord bot (no LLM)

Omit the `llm` section, set `"enabled": false`, or leave `base_url` empty:

```json
{
  "tts": {
    "model_id": "ResembleAI/chatterbox-turbo",
    "voice_prompt": "voices/my_voice.wav",
    "device": "auto"
  },
  "discord": {
    "http_port": 8765
  }
}
```

### Voice reference

- Set `tts.voice_prompt` to a WAV or OGG file path (relative to project root)
- A clean ~10 second clip works best for voice cloning

### Model variant

| `tts.model_variant` | Model | Notes |
|---------------------|-------|-------|
| `turbo` | [Chatterbox-Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | Faster; no exaggeration/pace controls |
| `standard` | [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) | Supports `exaggeration` and `cfg_weight` (pace) |

Standard-model controls (both default to `0.5`):

- `exaggeration` — expressiveness (`0.3` neutral, `0.7+` dramatic)
- `cfg_weight` — pace (`~0.3` slower if reference speaker is fast, higher = more deliberate)

Switch back to turbo:

```json
"tts": {
  "model_variant": "turbo",
  "model_id": "ResembleAI/chatterbox-turbo",
  ...
}
```

- Use a clean ~10 second clip with minimal background noise
- Chatterbox Turbo supports paralinguistic tags like `[laugh]`, `[chuckle]`, `[cough]`

### Device selection

`tts.device` can be `"auto"` (CUDA → MPS → CPU), `"cuda"`, `"mps"`, or `"cpu"`.

---

## ▶️ Running

### Text-only:

```bash
python chatbot_text_only.py
```

### With voice output:

```bash
python chatbot_text_to_speech.py
```

### Full voice interaction:

```bash
python chatbot_speech_to_speech.py
```

### Batch text-to-WAV export:

Splits input on blank lines (paragraphs), synthesizes each with Chatterbox Turbo, and writes one concatenated WAV:

```bash
python tts_export.py -o story.wav story.txt
python tts_export.py -o out.wav --text "Hello, world."
python tts_export.py -o out.wav --text $'First paragraph.\n\nSecond paragraph.'
cat story.txt | python tts_export.py -o story.wav
mise run export -- -o story.wav story.txt
```

### Discord TTS bot:

```bash
pip install -r requirements_discord.txt
python chatbot_discord.py
```

The bot reads credentials from `.env` (gitignored):
- `DISCORD_BOT_TOKEN` — your bot token
- `DISCORD_SERVER_ID` — your server (guild) ID
- `VOICE_CHANNEL_ID` — voice channel to auto-join on startup

**Auto-join on startup:** If `VOICE_CHANNEL_ID` is set in `.env`, the bot automatically joins that channel when it starts and waits for commands.

**Discord commands:**
- `/join` — Bot joins the voice channel you are currently in
- `/leave` — Bot leaves the voice channel
- `/say <text>` — Speak the given text in the voice channel
- `/ask <prompt>` — Ask the LLM and speak the response (requires LLM config)
- `/status` — Show connection and LLM status

**HTTP API** (starts automatically with the Discord bot):

| Endpoint | Method | Body | Description |
|----------|--------|------|-------------|
| `/health` | GET | — | Bot health and connection status |
| `/speak` | POST | `{"text": "Hello"}` | Queue text for TTS playback |
| `/ask` | POST | `{"prompt": "..."}` | LLM generate + TTS (requires LLM) |

```bash
# Health check
curl http://127.0.0.1:8765/health

# Speak text
curl -X POST http://127.0.0.1:8765/speak \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello everyone!"}'

# Ask LLM and speak response
curl -X POST http://127.0.0.1:8765/ask \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Tell me a fun fact about space"}'
```

If `discord.http_api_key` is set in config, include `Authorization: Bearer <key>` on all HTTP requests.

> ⚠️ **Permission Required:** The bot needs `Connect` and `Speak` permissions in the voice channel. If you get a `4017` error, check the bot's permissions in your server settings.

> 💡 You need to create a Discord bot at [Discord Developer Portal](https://discord.com/developers/applications) and invite it with the `bot` + `applications.commands` scopes. The bot needs `Connect` and `Speak` permissions in voice channels.

---

## 🔒 Fully Offline After First Setup

All models used in this project are **downloaded automatically on first run** and cached locally on your machine.  
After the initial download and setup, the chatbot runs **completely offline** without requiring any internet connection or API keys.  

> ⚠️ **Note:** The model files can be large (up to a few GB), so initial setup may take some time and bandwidth.

---

## 📓 Future Ideas

- 🔄 GUI interface
- 🌐 Web version using FastAPI
- 🌍 Multilingual support

---

## 📃 License

MIT License

---

## 🤝 Contribute

Feel free to contribute or expand the project. New voices or models are always welcome!
