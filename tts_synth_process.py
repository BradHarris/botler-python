"""Persistent subprocess for TTS inference (escapes the GIL for true overlap with playback)."""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("tts.synth_process")


def _preview(text: str, limit: int = 48) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3] + "..."


def _synth_process_main(
    request_q: mp.Queue,
    reply_q: mp.Queue,
    tts_cfg: dict,
    config_dir: str,
) -> None:
    """Child process entry point — loads the model once and handles synth jobs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s pid=%(process)d: %(message)s",
        force=True,
    )
    child_log = logging.getLogger("tts.synth_process.child")

    child_log.info("Subprocess starting — loading TTS model")
    load_started = time.perf_counter()

    from tts_engine import TTSEngine

    tts = TTSEngine(tts_cfg, Path(config_dir), _local=True)
    child_log.info(
        "Model ready in %.2fs (sample_rate=%s)",
        time.perf_counter() - load_started,
        tts.sample_rate,
    )
    reply_q.put(("ready", tts.sample_rate))

    while True:
        msg = request_q.get()
        if msg is None:
            child_log.info("Shutdown signal received")
            break

        job_id, path_str, text, target_rate = msg
        child_log.debug(
            "Job %d started → %s (%r)",
            job_id,
            path_str,
            _preview(text),
        )
        started = time.perf_counter()
        try:
            tts.synthesize_to_file(Path(path_str), text, target_rate=target_rate)
            elapsed = time.perf_counter() - started
            child_log.debug("Job %d finished in %.2fs → %s", job_id, elapsed, path_str)
            reply_q.put(("ok", job_id, path_str))
        except Exception as exc:
            elapsed = time.perf_counter() - started
            child_log.exception("Job %d failed after %.2fs: %s", job_id, elapsed, exc)
            reply_q.put(("error", job_id, repr(exc)))


class SynthProcessRunner:
    """Submit synthesis jobs to a background process; collect results by job id."""

    def __init__(self, tts_cfg: dict, config_dir: Path, start_timeout: float = 600.0):
        self._request_q: mp.Queue = mp.Queue()
        self._reply_q: mp.Queue = mp.Queue()
        self._pending_replies: dict[int, tuple[str, Any]] = {}
        self._next_job_id = 0
        self._process = mp.Process(
            target=_synth_process_main,
            args=(self._request_q, self._reply_q, tts_cfg, str(config_dir)),
            daemon=True,
        )
        log.info("Starting synth subprocess")
        started = time.perf_counter()
        self._process.start()

        status, sample_rate = self._reply_q.get(timeout=start_timeout)
        if status != "ready":
            raise RuntimeError(f"Synth process failed to start: {status}")
        self.sample_rate = sample_rate
        log.info(
            "Synth subprocess ready in %.2fs (pid=%s, sample_rate=%s)",
            time.perf_counter() - started,
            self._process.pid,
            sample_rate,
        )

    def submit(self, path: Path, text: str, target_rate: int) -> int:
        job_id = self._next_job_id
        self._next_job_id += 1
        log.debug(
            "Submitted job %d → %s (%r, rate=%s)",
            job_id,
            path,
            _preview(text),
            target_rate,
        )
        self._request_q.put((job_id, str(path), text, target_rate))
        return job_id

    def wait(self, job_id: int) -> Path:
        log.debug("Waiting for job %d", job_id)
        started = time.perf_counter()
        while True:
            if job_id in self._pending_replies:
                status, payload = self._pending_replies.pop(job_id)
                if status == "error":
                    raise RuntimeError(payload)
                log.debug(
                    "Job %d ready after %.2fs wait → %s",
                    job_id,
                    time.perf_counter() - started,
                    payload,
                )
                return Path(payload)

            status, jid, payload = self._reply_q.get()
            log.debug("Reply received for job %d (waiting for %d)", jid, job_id)
            self._pending_replies[jid] = (status, payload)

    def shutdown(self) -> None:
        if self._process.is_alive():
            log.info("Shutting down synth subprocess (pid=%s)", self._process.pid)
            self._request_q.put(None)
            self._process.join(timeout=10)
            if self._process.is_alive():
                log.warning("Synth subprocess did not exit; terminating")
                self._process.terminate()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass
