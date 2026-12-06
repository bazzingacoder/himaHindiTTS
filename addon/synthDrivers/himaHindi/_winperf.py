"""Keep speech generation on fast processor cores.

On laptops with performance and efficiency cores (Intel 12th gen and later), Windows 11 runs threads it considers
background work on the slow efficiency cores ("EcoQoS" power throttling). NVDA usually has no window in front, so
speech generation can be throttled that way. These calls opt the NVDA process out of execution-speed throttling and
give the two speech threads above-normal priority. They are no-ops where unsupported.
"""
import ctypes
import sys

ProcessPowerThrottling = 4
ThreadPowerThrottling = 3
POWER_THROTTLING_EXECUTION_SPEED = 0x1
THREAD_PRIORITY_ABOVE_NORMAL = 1


class _POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def _k32():
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetCurrentThread.restype = wintypes.HANDLE
    for f in (k.SetProcessInformation, k.SetThreadInformation):
        f.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        f.restype = wintypes.BOOL
    k.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    k.SetThreadPriority.restype = wintypes.BOOL
    return k


def _state_off():
    return _POWER_THROTTLING_STATE(1, POWER_THROTTLING_EXECUTION_SPEED, 0)


def no_power_throttling():
    if sys.platform != "win32":
        return False
    try:
        k32 = _k32()
        st = _state_off()
        return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), ProcessPowerThrottling,
                                              ctypes.byref(st), ctypes.sizeof(st)))
    except Exception:
        return False


def raise_thread_priority():
    if sys.platform != "win32":
        return False
    try:
        k32 = _k32()
        h = k32.GetCurrentThread()
        st = _state_off()
        k32.SetThreadInformation(h, ThreadPowerThrottling, ctypes.byref(st), ctypes.sizeof(st))
        return bool(k32.SetThreadPriority(h, THREAD_PRIORITY_ABOVE_NORMAL))
    except Exception:
        return False
