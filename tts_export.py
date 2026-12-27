#!/usr/bin/env python3
"""Export text to a single WAV file using Chatterbox TTS."""

from __future__ import annotations

import load_env  # noqa: F401 — load .env before other imports

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io.wavfile

from tts_engine import TTSEngine, resolve_model_variant


def split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs on blank lines only."""
    parts = re.split(r"\n\s*\n+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def read_input(input_arg: str | None, text_arg: str | None) -> str:
    if text_arg is not None:
        if input_arg is not None:
            raise SystemExit("Use either --text or an input file, not both")
        return text_arg

    if input_arg in (None, "-"):
        if sys.stdin.isatty():
            raise SystemExit(
                "No input: use --text, provide a file path, or pipe text via stdin"
            )
        return sys.stdin.read()

    return Path(input_arg).read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export text to a WAV file using Chatterbox TTS",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output WAV file path",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.json",
        help="Config file (default: config.json)",
    )
    parser.add_argument(
        "--voice-prompt",
        help="Override tts.voice_prompt from config",
    )
    parser.add_argument(
        "--device",
        help="Override tts.device from config (auto, cuda, mps, cpu)",
    )
    parser.add_argument(
        "--model-variant",
        choices=["turbo", "standard"],
        help="Override tts.model_variant from config",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        help="Override tts.exaggeration (standard model only; default 0.5)",
    )
    parser.add_argument(
        "--cfg-weight",
        type=float,
        help="Override tts.cfg_weight / pace (standard model only; lower=slower)",
    )
    parser.add_argument(
        "-t",
        "--text",
        help="Input text directly (use \\n\\n in the shell for paragraph breaks)",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Input text file (default: stdin)",
    )
    args = parser.parse_args()

    text = read_input(args.input, args.text)
    if not text.strip():
        raise SystemExit("Input is empty")

    paragraphs = split_paragraphs(text)
    if not paragraphs:
        raise SystemExit("No paragraphs found in input")

    config_path = Path(args.config)
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    tts_cfg = dict(config["tts"])
    if args.voice_prompt:
        tts_cfg["voice_prompt"] = args.voice_prompt
    if args.device:
        tts_cfg["device"] = args.device
    if args.model_variant:
        tts_cfg["model_variant"] = args.model_variant
    if args.exaggeration is not None:
        tts_cfg["exaggeration"] = args.exaggeration
    if args.cfg_weight is not None:
        tts_cfg["cfg_weight"] = args.cfg_weight

    variant = resolve_model_variant(tts_cfg)
    default_model_id = (
        "ResembleAI/chatterbox-turbo"
        if variant == "turbo"
        else "ResembleAI/chatterbox"
    )
    model_id = tts_cfg.get("model_id", default_model_id)
    print(f"Loading TTS model: {model_id} ({variant})", file=sys.stderr)
    tts = TTSEngine(tts_cfg, config_path.parent, _local=True)

    segments: list[np.ndarray] = []
    total = len(paragraphs)
    for index, paragraph in enumerate(paragraphs, start=1):
        print(f"Synthesizing paragraph {index}/{total}...", file=sys.stderr)
        pcm_bytes = tts.synthesize(paragraph, target_rate=tts.sample_rate)
        if pcm_bytes:
            segments.append(np.frombuffer(pcm_bytes, dtype=np.int16))

    if not segments:
        raise SystemExit("Synthesis produced no audio")

    pcm = np.concatenate(segments)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.wavfile.write(output_path, rate=tts.sample_rate, data=pcm)
    duration_s = len(pcm) / tts.sample_rate
    print(f"Wrote {output_path} ({duration_s:.1f}s, {total} paragraph(s))", file=sys.stderr)


if __name__ == "__main__":
    main()
