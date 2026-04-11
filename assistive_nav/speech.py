from __future__ import annotations

import asyncio
import importlib
import os
import queue
import tempfile
import threading
import time

import pyttsx3

from .utils import clamp


class SpeechWorker:
    def __init__(
        self,
        rate: int,
        volume: float,
        min_gap_sec: float,
        tts_engine: str = "pyttsx3",
        edge_voice: str = "en-US-AriaNeural",
        edge_rate: str = "+0%",
        debug: bool = False,
        fallback_on_error: bool = True,
    ) -> None:
        self._rate = rate
        self._volume = clamp(volume, 0.0, 1.0)
        self._debug = debug
        self._fallback_on_error = fallback_on_error
        self._consecutive_failures = 0
        self._tts_engine = tts_engine.strip().lower()
        self._edge_voice = edge_voice
        self._edge_rate = edge_rate
        self._engine = None
        self._edge_tts_module = None
        self._playsound_func = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._use_worker = False

        if self._tts_engine == "edge":
            try:
                self._edge_tts_module = importlib.import_module("edge_tts")
                playsound_module = importlib.import_module("playsound")
                self._playsound_func = getattr(playsound_module, "playsound")
            except Exception:
                print("edge-tts is not installed. Falling back to pyttsx3 (SAPI5).")
                self._tts_engine = "pyttsx3"

        if self._tts_engine == "pyttsx3":
            self._init_pyttsx3()

        self._use_worker = self._tts_engine == "edge"

        self._min_gap_sec = min_gap_sec
        self._last_spoken_time = 0.0
        if self._use_worker:
            self._start_worker()
        else:
            self._status(f"sync mode enabled for backend '{self._tts_engine}'")

    def _log(self, message: str) -> None:
        if self._debug:
            print(f"[TTS] {message}", flush=True)

    def _status(self, message: str) -> None:
        print(f"[TTS] {message}", flush=True)

    def _start_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="tts-worker",
            daemon=True,
        )
        self._worker_thread.start()
        self._status(f"worker started with backend '{self._tts_engine}'")

    def _init_pyttsx3(self) -> None:
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", self._rate)
        self._engine.setProperty("volume", self._volume)
        self._log("pyttsx3 initialized")

    def _reset_pyttsx3_engine(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None

        self._init_pyttsx3()

    def engine_name(self) -> str:
        return self._tts_engine

    def pending_count(self) -> int:
        if not self._use_worker:
            return 0
        return self._queue.qsize()

    def stop(self) -> None:
        if self._use_worker:
            if self._stop_event.is_set():
                return

            self._stop_event.set()
            self._queue.put(None)

            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=3.0)

            self._status("worker stopped")

        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None

        if not self._use_worker:
            self._status("tts stopped")

    def _worker_loop(self) -> None:
        self._log("worker loop started")
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if text is None:
                self._queue.task_done()
                break

            self._speak_once(text)
            self._queue.task_done()

        self._log("worker loop exited")

    def _wait_for_gap(self) -> None:
        now = time.time()
        wait_time = self._min_gap_sec - (now - self._last_spoken_time)
        if wait_time > 0:
            self._log(f"waiting {wait_time:.2f}s before speaking")
            time.sleep(wait_time)

    def speak(self, text: str) -> None:
        if not text.strip():
            return

        if not self._use_worker:
            self._speak_once(text)
            return

        if self._stop_event.is_set():
            self._status("drop message because worker is stopping")
            return

        self._queue.put(text)
        preview = text if len(text) <= 120 else (text[:117] + "...")
        self._status(f"queued message (pending={self._queue.qsize()}): {preview}")

    def _speak_once(self, text: str) -> None:
        preview = text if len(text) <= 120 else (text[:117] + "...")
        self._status(f"speaking with {self._tts_engine}: {preview}")

        try:
            self._wait_for_gap()
            self._log(f"speak start using {self._tts_engine}")
            start_time = time.time()

            if self._tts_engine == "edge":
                self._speak_edge(text)
            else:
                self._reset_pyttsx3_engine()
                if self._engine is None:
                    raise RuntimeError("pyttsx3 engine is not initialized")
                self._status("pyttsx3 engine ready")
                self._status("pyttsx3 playback start")
                self._engine.say(text)
                self._engine.runAndWait()
                self._status("pyttsx3 playback end")

                try:
                    self._engine.stop()
                except Exception:
                    pass
                self._engine = None

            self._last_spoken_time = time.time()
            self._consecutive_failures = 0
            elapsed = self._last_spoken_time - start_time
            self._status(f"speech completed in {elapsed:.2f}s")
        except Exception as exc:
            self._consecutive_failures += 1
            print(
                f"Speech error ({self._tts_engine}, #{self._consecutive_failures}): {exc}",
                flush=True,
            )

            if self._fallback_on_error and self._tts_engine == "edge":
                try:
                    self._tts_engine = "pyttsx3"
                    self._init_pyttsx3()
                    print("TTS fallback activated: switched to pyttsx3.", flush=True)
                    self._log("retrying failed message with pyttsx3")
                    if self._engine is not None:
                        self._engine.say(text)
                        self._engine.runAndWait()
                        self._last_spoken_time = time.time()
                        self._consecutive_failures = 0
                        self._status("fallback speech completed")
                        self._log("fallback speech completed")
                except Exception as fallback_exc:
                    print(f"TTS fallback failed: {fallback_exc}", flush=True)

    def _speak_edge(self, text: str) -> None:
        if self._edge_tts_module is None or self._playsound_func is None:
            raise RuntimeError("edge-tts dependencies are unavailable")

        temp_audio_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_file:
                temp_audio_path = temp_file.name

            communicate = self._edge_tts_module.Communicate(
                text=text,
                voice=self._edge_voice,
                rate=self._edge_rate,
            )
            self._log(f"edge synth start: voice={self._edge_voice}, rate={self._edge_rate}")
            asyncio.run(communicate.save(temp_audio_path))
            self._log("edge audio generated, playing")
            self._playsound_func(temp_audio_path, block=True)
            self._log("edge audio playback finished")
        finally:
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except OSError:
                    pass
