# Hima TTS: an offline Hindi voice for NVDA.
# Speech model: Prahaladha/hima-tts-nano-hi (built-in voices), run with ONNX Runtime.
"""NVDA synthesizer driver for the Hima Hindi text-to-speech model.

Two worker threads share the work so the processor time of each overlaps:
  generator thread  text -> tokens -> latent frames (speech model), sent on in growing blocks
  audio thread      latent frames -> audio (codec) -> speed/pitch (Sonic) -> NVDA's audio output, plus indexes
"""
import os
import queue
import threading
import time
import zlib
from collections import OrderedDict

import config
import nvwave
from logHandler import log
from synthDriverHandler import SynthDriver as _BaseSynthDriver, VoiceInfo, synthIndexReached, synthDoneSpeaking
from speech.commands import (
    BreakCommand,
    CharacterModeCommand,
    IndexCommand,
    LangChangeCommand,
    PitchCommand,
    RateCommand,
    VolumeCommand,
)

try:
    import addonHandler
    addonHandler.initTranslation()
except Exception:
    pass

try:
    _
except NameError:  # outside NVDA's translation set-up
    def _(s):
        return s

from . import _deps
from . import _winperf

HERE = os.path.dirname(os.path.abspath(__file__))
LANGUAGE = "hi"
DEFAULT_VOICE = "Meera"
DATA = os.path.join(HERE, "data")
SAMPLE_RATE = 24000
GAP_S = 0.12             # silence between the pieces of a long text
OUTPUT_GAIN = 1.4        # the model speaks quietly next to other NVDA voices
CACHE_MAX_ITEMS = 400    # short phrases (control names, menu items) are kept so they speak at once next time
CACHE_MAX_CHARS = 60
BLOCKS = (2, 4, 8)       # frames per block sent to the audio thread: first sound after 2 frames (0.16 s of speech)
DATA_FILES = ("backbone.onnx", "flow.onnx", "codec.onnx", "embed.safetensors", "voices.safetensors",
              "voices.json", "tokenizer.model")

Sonic = None  # set once the bundled NumPy is importable (see SynthDriver.__init__)


def _output_device():
    try:
        return config.conf["audio"]["outputDevice"]
    except KeyError:
        return config.conf["speech"]["outputDevice"]


class SynthDriver(_BaseSynthDriver):
    name = "himaHindi"
    # Translators: Description for the Hima speech synthesizer.
    description = _("Hima Hindi (offline)")

    supportedSettings = tuple(s for s in (
        _BaseSynthDriver.VoiceSetting(),
        _BaseSynthDriver.RateSetting(),
        _BaseSynthDriver.RateBoostSetting() if hasattr(_BaseSynthDriver, "RateBoostSetting") else None,
        _BaseSynthDriver.PitchSetting(),
        _BaseSynthDriver.VolumeSetting(),
    ) if s is not None)
    supportedCommands = {IndexCommand, BreakCommand, CharacterModeCommand, LangChangeCommand,
                         PitchCommand, RateCommand, VolumeCommand}
    supportedNotifications = {synthIndexReached, synthDoneSpeaking}

    @classmethod
    def check(cls):
        return all(os.path.isfile(os.path.join(DATA, f)) for f in DATA_FILES) and os.path.isdir(_deps.LIB_DIR)

    def __init__(self):
        super().__init__()
        t0 = time.perf_counter()
        _deps.setup()
        _winperf.no_power_throttling()
        from .ortengine import HimaEngine
        from .frontend import Frontend
        global Sonic
        try:
            from ._sonicwrap import Sonic
        except Exception:
            Sonic = None
            log.warning("Hima: NVDA's Sonic library is not available; rate and pitch changes are disabled", exc_info=True)
        self._engine = HimaEngine(DATA, threads=_deps.ORT_THREADS)
        self._frontend = Frontend(os.path.join(DATA, "tokenizer.model"), language=LANGUAGE)
        self._engine.warm_up()
        self._voiceNames = [n for n, _g in self._engine.voices]
        self._voiceGender = dict(self._engine.voices)
        self._voice = DEFAULT_VOICE if DEFAULT_VOICE in self._voiceNames else self._voiceNames[0]
        self._rate = 50
        self._rateBoost = False
        self._pitch = 50
        self._volume = 100
        self._gen = 0
        self._genLock = threading.Lock()
        self._cache = OrderedDict()
        self._player = nvwave.WavePlayer(channels=1, samplesPerSec=SAMPLE_RATE, bitsPerSample=16,
                                         outputDevice=_output_device())
        self._jobs = queue.Queue()
        self._audioQ = queue.Queue()
        self._genThread = threading.Thread(target=self._genLoop, name="HimaTTS-generate", daemon=True)
        self._audioThread = threading.Thread(target=self._audioLoop, name="HimaTTS-audio", daemon=True)
        self._genThread.start()
        self._audioThread.start()
        log.info("Hima: ready in %.2f s (%s, %d threads)" % (time.perf_counter() - t0, _deps.PY_TAG, _deps.ORT_THREADS))

    def terminate(self):
        self.cancel()
        self._jobs.put(None)
        self._audioQ.put(None)
        self._genThread.join(5)
        self._audioThread.join(5)
        try:
            self._player.close()
        except Exception:
            pass
        self._player = None
        super().terminate()

    # ---- settings ------------------------------------------------------------------------------------------
    def _get_availableVoices(self):
        out = OrderedDict()
        for n in self._voiceNames:
            # Translators: a voice name with its gender, e.g. "Meera (female)".
            label = "%s (%s)" % (n, _("female") if self._voiceGender.get(n) == "female" else _("male"))
            out[n] = VoiceInfo(n, label, LANGUAGE)
        return out

    def _get_availableLanguages(self):
        return {LANGUAGE, "en"}

    def _get_language(self):
        return LANGUAGE

    def _get_voice(self):
        return self._voice

    def _set_voice(self, v):
        if v in self._voiceNames:
            self._voice = v

    def _get_rate(self):
        return self._rate

    def _set_rate(self, v):
        self._rate = int(v)

    def _get_rateBoost(self):
        return self._rateBoost

    def _set_rateBoost(self, v):
        self._rateBoost = bool(v)

    def _get_pitch(self):
        return self._pitch

    def _set_pitch(self, v):
        self._pitch = int(v)

    def _get_volume(self):
        return self._volume

    def _set_volume(self, v):
        self._volume = int(v)

    @staticmethod
    def _speedFor(rate, boost):
        """0-100 -> speaking speed. 50 is the model's own pace; 100 is 2.5x (5x with rate boost); 0 is half speed."""
        sp = 0.5 + rate / 100.0 if rate <= 50 else 1.0 + (rate - 50) * 0.03
        return sp * 2.0 if boost else sp

    @staticmethod
    def _pitchFor(pitch):
        return 0.6 + pitch * 0.008          # 0.6 .. 1.4, 50 -> 1.0

    # ---- speaking ------------------------------------------------------------------------------------------
    def speak(self, speechSequence):
        rate, pitch, volume = self._rate, self._pitch, self._volume
        items = []
        texts = []

        def flushText():
            if texts:
                items.append(("text", " ".join(texts), self._voice, self._speedFor(rate, self._rateBoost),
                              self._pitchFor(pitch), volume / 100.0))
                texts.clear()

        for item in speechSequence:
            if isinstance(item, str):
                if item.strip():
                    texts.append(item)
            elif isinstance(item, IndexCommand):
                flushText()
                items.append(("index", item.index))
            elif isinstance(item, BreakCommand):
                flushText()
                items.append(("break", item.time))
            elif isinstance(item, PitchCommand):
                flushText()
                pitch = item.newValue
            elif isinstance(item, RateCommand):
                flushText()
                rate = item.newValue
            elif isinstance(item, VolumeCommand):
                flushText()
                volume = item.newValue
            # CharacterModeCommand / LangChangeCommand: the model reads Hindi and English text as it is.
        flushText()
        with self._genLock:
            gen = self._gen
        self._jobs.put((gen, time.perf_counter(), items))

    def cancel(self):
        with self._genLock:
            self._gen += 1
        for q in (self._jobs, self._audioQ):
            try:
                while True:
                    item = q.get_nowait()
                    if item is None:          # keep a shutdown request
                        q.put(None)
                        break
            except queue.Empty:
                pass
        if self._player:
            self._player.stop()

    def pause(self, switch):
        if self._player:
            self._player.pause(switch)

    def _cancelled(self, gen):
        return gen != self._gen

    # ---- generator thread ----------------------------------------------------------------------------------
    def _genLoop(self):
        _winperf.raise_thread_priority()
        while True:
            job = self._jobs.get()
            if job is None:
                return
            gen, t_req, items = job
            if self._cancelled(gen):
                continue
            try:
                self._generate(gen, t_req, items)
            except Exception:
                log.error("Hima: speech generation failed", exc_info=True)
            self._audioQ.put(("done", gen))

    def _generate(self, gen, t_req, items):
        put = self._audioQ.put
        for item in items:
            if self._cancelled(gen):
                return
            kind = item[0]
            if kind == "index":
                put(("index", gen, item[1]))
            elif kind == "break":
                ms = max(0, int(item[1]))
                if ms:
                    put(("silence", gen, ms / 1000.0))
            else:
                self._generateText(gen, t_req, *item[1:])

    def _generateText(self, gen, t_req, text, voice, speed, pitch, gain):
        import numpy as np
        from .frontend import split_text
        put = self._audioQ.put
        cancel = lambda: self._cancelled(gen)
        put(("begin", gen, speed, pitch, gain))
        first = True
        for piece in split_text(text):
            if cancel():
                return
            norm, ids = self._frontend.encode(piece)
            if not ids:
                continue
            if not first:
                put(("silence", gen, GAP_S))
            first = False
            key = (voice, norm)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                put(("pcm", gen, cached))
                continue
            t0 = time.perf_counter()
            limit = min(375, self._engine.frame_limit(norm))
            seed = zlib.crc32(("%s|%s" % (voice, norm)).encode("utf-8"))
            cacheable = len(norm) <= CACHE_MAX_CHARS
            put(("sentence", gen, key if cacheable else None))
            pending, bi, n = [], 0, 0
            for f in self._engine.frames(ids, voice, limit, seed=seed, cancel=cancel):
                pending.append(f)
                n += 1
                if len(pending) >= BLOCKS[min(bi, len(BLOCKS) - 1)]:
                    put(("lat", gen, np.stack(pending)))
                    if bi == 0:
                        log.debug("Hima: first block %.0f ms after request" % ((time.perf_counter() - t_req) * 1000))
                    pending, bi = [], bi + 1
            if cancel():
                return
            if pending:
                put(("lat", gen, np.stack(pending)))
            put(("sentence_end", gen, key if cacheable else None))
            dt = time.perf_counter() - t0
            if n:
                log.debug("Hima: %d frames in %.0f ms (%.1f ms per 80 ms of speech): %r" % (n, dt * 1000, dt * 1000 / n, norm[:40]))
        put(("end", gen))

    # ---- audio thread --------------------------------------------------------------------------------------
    def _audioLoop(self):
        _winperf.raise_thread_priority()
        import numpy as np
        codec = None
        sonic = None
        gain = 1.0
        collect = None        # decoded audio of the current sentence, for the phrase cache
        collectKey = None
        while True:
            item = self._audioQ.get()
            if item is None:
                return
            kind, gen = item[0], item[1]
            if self._cancelled(gen):
                codec, sonic, collect = None, None, None
                continue
            try:
                if kind == "begin":
                    _k, _g, speed, pitch, g = item
                    gain = g * OUTPUT_GAIN
                    sonic = None
                    if Sonic is not None and (abs(speed - 1.0) > 1e-3 or abs(pitch - 1.0) > 1e-3):
                        sonic = Sonic(SAMPLE_RATE, speed, pitch)
                elif kind == "sentence":
                    codec = self._engine.codec()
                    collectKey = item[2]
                    collect = [] if collectKey is not None else None
                elif kind == "lat":
                    audio = codec.decode(item[2])
                    if collect is not None:
                        collect.append(audio)
                    self._play(gen, audio, gain, sonic, np)
                elif kind == "sentence_end":
                    if collect and collectKey is not None and not self._cancelled(gen):
                        self._cache[collectKey] = np.concatenate(collect)
                        if len(self._cache) > CACHE_MAX_ITEMS:
                            self._cache.popitem(last=False)
                    collect, collectKey = None, None
                elif kind == "pcm":
                    self._play(gen, item[2], gain, sonic, np)
                elif kind == "silence":
                    self._play(gen, np.zeros(int(item[2] * SAMPLE_RATE), np.float32), gain, sonic, np)
                elif kind == "end":
                    if sonic is not None:
                        self._feed(gen, sonic.flush(), np)
                    sonic = None
                elif kind == "index":
                    idx = item[2]
                    if not self._cancelled(gen):
                        self._player.feed(None, 0, lambda idx=idx: synthIndexReached.notify(synth=self, index=idx))
                elif kind == "done":
                    if not self._cancelled(gen):
                        self._player.idle()
                        if not self._cancelled(gen):
                            synthDoneSpeaking.notify(synth=self)
            except Exception:
                log.error("Hima: audio output failed", exc_info=True)

    def _play(self, gen, audio, gain, sonic, np):
        if not len(audio) or self._cancelled(gen):
            return
        pcm = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
        if sonic is not None:
            pcm = sonic.process(pcm)
        self._feed(gen, pcm, np)

    def _feed(self, gen, pcm, np):
        if len(pcm) and not self._cancelled(gen):
            self._player.feed((np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())
