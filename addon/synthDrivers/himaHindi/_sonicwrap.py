"""Speed and pitch changes through the Sonic library that ships with NVDA (synthDrivers/sonic.dll)."""
import ctypes

import numpy as np
from synthDrivers import _sonic


class Sonic:
    def __init__(self, sample_rate, speed=1.0, pitch=1.0):
        _sonic.initialize()
        self.s = _sonic.SonicStream(sample_rate, 1)
        self.s.speed = float(speed)
        self.s.pitch = float(pitch)

    def _read(self):
        n = self.s.samplesAvailable
        if n <= 0:
            return np.zeros(0, np.float32)
        buf = self.s.readFloat()
        return np.frombuffer(buf, dtype=np.float32, count=len(buf)).copy()

    def process(self, pcm):
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        self.s.writeFloat(pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(pcm))
        return self._read()

    def flush(self):
        self.s.flush()
        return self._read()
