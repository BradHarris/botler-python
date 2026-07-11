"""Pipelined TTS playback — subprocess synthesis overlaps with threaded playback."""

from __future__ import annotations

import asyncio
import logging
import queue
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import sounddevice as sd

log = logging.getLogger("tts.pipeline")

_SENTINEL = object()
_CLOSING_QUOTES = frozenset({'"', "\u201d"})
_OPENING_QUOTES = frozenset({'"', "\u201c"})


def read_multiline_input(prompt: str = "You: ") -> str:
    """
    Read user input from stdin.

    When multiple lines are pasted at once, drain remaining bytes from the stdin
    buffer after the first line (select() is unreliable on macOS TTY).
    """
    import sys

    print(prompt, end="", flush=True)
    try:
        first = sys.stdin.readline()
    except EOFError:
        return ""

    if not first:
        return ""

    first = first.rstrip("\n\r")
    if first.lower().strip() == "exit":
        return first

    lines = [first] if first.strip() else []

    if sys.platform != "win32":
        import fcntl
        import os
        import select

        fd = sys.stdin.fileno()
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        pending = ""
        try:
            fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
            while True:
                try:
                    chunk = sys.stdin.read(65536)
                    if not chunk:
                        break
                    pending += chunk
                except BlockingIOError:
                    break
        finally:
            fcntl.fcntl(fd, fcntl.F_SETFL, flags)

        if pending:
            for line in pending.splitlines():
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)

        # macOS TTY paste: lines ending with a blank line (\n\n) are complete, but the
        # next paragraph may still sit in the terminal line buffer until Enter is pressed.
        if pending.endswith("\n\n"):
            try:
                extra = sys.stdin.readline()
            except EOFError:
                extra = ""
            if extra:
                extra = extra.rstrip("\n\r")
                if extra.strip():
                    lines.append(extra.strip())
        else:
            # Short grace for bytes still landing immediately after the drain.
            grace_until = time.monotonic() + 0.15
            while time.monotonic() < grace_until:
                ready, _, _ = select.select([sys.stdin], [], [], 0.01)
                if not ready:
                    continue
                extra = sys.stdin.readline()
                if not extra:
                    break
                extra = extra.rstrip("\n\r")
                if extra.strip():
                    lines.append(extra.strip())
                grace_until = time.monotonic() + 0.05
    else:
        import select

        try:
            while sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().rstrip("\n\r")
                if not line.strip():
                    break
                lines.append(line)
        except (OSError, ValueError):
            pass

    if len(lines) > 1:
        log.debug("Read %d lines from stdin (multi-line paste)", len(lines))

    return "\n".join(lines)


def _split_on_sentence_breaks(paragraph: str) -> list[str]:
    """Split on dialogue and sentence boundaries, keeping punctuation on each batch."""
    paragraph = paragraph.strip()
    if not paragraph:
        return []

    batches: list[str] = []
    start = 0
    i = 0
    while i < len(paragraph):
        if paragraph[i] == ".":
            # ."  or ."  (period + quote + space) — keep ." on the previous batch
            if (
                i + 2 < len(paragraph)
                and paragraph[i + 2] == " "
                and paragraph[i + 1] in _CLOSING_QUOTES | _OPENING_QUOTES
            ):
                sentence = paragraph[start : i + 2].strip()
                if sentence:
                    batches.append(sentence)
                start = i + 3
                i = start
                continue

            # . "  (period + space + opening quote) — keep ." on the previous batch
            if (
                i + 2 < len(paragraph)
                and paragraph[i + 1] == " "
                and paragraph[i + 2] in _OPENING_QUOTES
            ):
                sentence = paragraph[start : i + 3].strip()
                if sentence:
                    batches.append(sentence)
                start = i + 3
                i = start
                continue

            # .  (plain sentence end)
            if i + 1 < len(paragraph) and paragraph[i + 1] == " ":
                sentence = paragraph[start : i + 1].strip()
                if sentence:
                    batches.append(sentence)
                start = i + 2
                i = start
                continue
        i += 1

    tail = paragraph[start:].strip()
    if tail:
        batches.append(tail)

    return batches if batches else [paragraph]


def split_text_batches(text: str) -> list[str]:
    """Split text into synthesis batches by line breaks and '. ' sentence boundaries."""
    if not text or not text.strip():
        return []

    batches: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        batches.extend(_split_on_sentence_breaks(line))

    return batches if batches else [text.strip()]


def _preview(text: str, limit: int = 48) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3] + "..."


def read_wav_pcm(path: Path, target_rate: int) -> bytes:
    """Read a WAV file and return mono int16 PCM bytes."""
    rate, data = scipy.io.wavfile.read(path)
    if data.ndim > 1:
        data = data[:, 0]
    if data.dtype != np.int16:
        if np.issubdtype(data.dtype, np.floating):
            data = np.clip(data, -1.0, 1.0)
            data = (data * 32767).astype(np.int16)
        else:
            data = data.astype(np.int16)

    if rate != target_rate and len(data) > 0:
        from tts_engine import resample_pcm

        data = resample_pcm(data, rate, target_rate)

    return data.tobytes()


def play_wav_file(path: Path):
    """Play a WAV file using blocking sounddevice playback."""
    rate, data = scipy.io.wavfile.read(path)
    if data.size == 0:
        return
    if data.ndim > 1:
        data = data[:, 0]
    sd.play(data, rate, blocking=True)


def _play_worker(
    play_q: queue.Queue,
    errors: list[BaseException],
    stop_event: threading.Event,
):
    thread_name = threading.current_thread().name
    while True:
        item = play_q.get()
        if item is _SENTINEL:
            log.debug("[%s] Playback worker finished", thread_name)
            break
        if stop_event.is_set():
            log.debug("[%s] Skipping playback (stopped): %s", thread_name, item)
            continue
        try:
            log.debug("[%s] Playing %s", thread_name, item.name)
            started = time.perf_counter()
            play_wav_file(item)
            log.debug(
                "[%s] Finished playing %s in %.2fs",
                thread_name,
                item.name,
                time.perf_counter() - started,
            )
        except BaseException as exc:
            log.exception("[%s] Playback failed for %s", thread_name, item)
            errors.append(exc)
        finally:
            item.unlink(missing_ok=True)
            log.debug("[%s] Deleted %s", thread_name, item)


def _run_file_pipeline(tts, batches: list[str], target_rate: int, stop_event: threading.Event):
    """Synthesize in subprocess; play on a dedicated thread."""
    thread_name = threading.current_thread().name
    log.info(
        "[%s] Pipeline starting — %d batch(es), target_rate=%s",
        thread_name,
        len(batches),
        target_rate,
    )
    for index, batch in enumerate(batches):
        log.debug("[%s]   batch %d: %r", thread_name, index + 1, _preview(batch))

    errors: list[BaseException] = []
    play_q: queue.Queue[Path | object] = queue.Queue()

    with tempfile.TemporaryDirectory(prefix="tts_") as temp_dir:
        temp_path = Path(temp_dir)
        paths = [temp_path / f"{index:04d}.wav" for index in range(len(batches))]
        log.debug("[%s] Temp directory: %s", thread_name, temp_path)

        play_thread = threading.Thread(
            target=_play_worker,
            args=(play_q, errors, stop_event),
            name="tts-play",
            daemon=True,
        )
        play_thread.start()
        log.debug("[%s] Playback thread started", thread_name)

        try:
            first_job = tts.submit_synthesis(paths[0], batches[0], target_rate)
            pending_job = first_job

            for index in range(len(batches)):
                if stop_event.is_set():
                    log.info("[%s] Pipeline stopped before batch %d", thread_name, index)
                    break

                log.debug(
                    "[%s] Batch %d/%d — waiting for synth job %d (%r)",
                    thread_name,
                    index + 1,
                    len(batches),
                    pending_job,
                    _preview(batches[index]),
                )
                path = tts.wait_synthesis(pending_job)

                if index + 1 < len(batches):
                    pending_job = tts.submit_synthesis(
                        paths[index + 1], batches[index + 1], target_rate
                    )
                    log.debug(
                        "[%s] Batch %d/%d — queued synth job %d while playback pending",
                        thread_name,
                        index + 2,
                        len(batches),
                        pending_job,
                    )

                log.debug("[%s] Batch %d/%d — enqueueing playback %s", thread_name, index + 1, len(batches), path.name)
                play_q.put(path)

            play_q.put(_SENTINEL)
            play_thread.join()
            log.info("[%s] Pipeline finished", thread_name)
        except BaseException:
            log.exception("[%s] Pipeline failed", thread_name)
            play_q.put(_SENTINEL)
            play_thread.join(timeout=1.0)
            raise

    if errors:
        raise errors[0]


class PipelinedSpeaker:
    """Synthesize in a subprocess; play each line on a dedicated thread."""

    def __init__(self, tts, target_rate: int):
        self.tts = tts
        self.target_rate = target_rate
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def speak(self, text: str):
        batches = split_text_batches(text)
        if not batches:
            return

        self._stop_event.clear()
        _run_file_pipeline(self.tts, batches, self.target_rate, self._stop_event)


async def speak_pipelined_async(
    tts,
    text: str,
    target_rate: int,
    play_pcm,
):
    """
    Async pipelined playback via temp WAV files.

    Synthesis runs in a subprocess; playback runs on the event loop.
    """
    batches = split_text_batches(text)
    if not batches:
        return

    log.info(
        "Async pipeline starting — %d batch(es), target_rate=%s",
        len(batches),
        target_rate,
    )

    with tempfile.TemporaryDirectory(prefix="tts_") as temp_dir:
        temp_path = Path(temp_dir)
        paths = [temp_path / f"{index:04d}.wav" for index in range(len(batches))]
        log.debug("Async pipeline temp directory: %s", temp_path)

        first_job = tts.submit_synthesis(paths[0], batches[0], target_rate)
        pending_job = first_job

        for index in range(len(batches)):
            log.debug(
                "Async batch %d/%d — waiting for synth job %d (%r)",
                index + 1,
                len(batches),
                pending_job,
                _preview(batches[index]),
            )
            path = await asyncio.to_thread(tts.wait_synthesis, pending_job)

            if index + 1 < len(batches):
                pending_job = tts.submit_synthesis(
                    paths[index + 1], batches[index + 1], target_rate
                )
                log.debug(
                    "Async batch %d/%d — queued synth job %d before playback",
                    index + 2,
                    len(batches),
                    pending_job,
                )

            log.debug("Async batch %d/%d — playing %s", index + 1, len(batches), path.name)
            pcm = await asyncio.to_thread(read_wav_pcm, path, target_rate)
            play_started = time.perf_counter()
            await play_pcm(pcm)
            log.debug(
                "Async batch %d/%d — playback done in %.2fs",
                index + 1,
                len(batches),
                time.perf_counter() - play_started,
            )
            await asyncio.to_thread(lambda p=path: p.unlink(missing_ok=True))

        log.info("Async pipeline finished")
