"""Make the bundled libraries (NumPy, SentencePiece) importable inside NVDA.

NVDA 2026.1 and later run 64-bit Python 3.13; the add-on carries the libraries for it in lib/py313_x64
(NumPy, SentencePiece, ONNX Runtime and the Microsoft C++ runtime DLLs that ONNX Runtime needs).
(32-bit NVDA 2025.x is not supported: 32-bit NumPy has no fast matrix library, too slow for this model.) NVDA itself is frozen with py2exe and only carries the parts of the Python
standard library that it uses, so the add-on also carries the rest (stdlib.zip), used only for modules NVDA lacks.
"""
import importlib.abc
import importlib.machinery
import os
import struct
import sys
import zipimport

HERE = os.path.dirname(os.path.abspath(__file__))
PY_TAG = "py%d%d_%s" % (sys.version_info[0], sys.version_info[1], "x64" if struct.calcsize("P") == 8 else "x86")
LIB_DIR = os.path.join(HERE, "lib", PY_TAG)


class _StdlibFallback(importlib.abc.MetaPathFinder):
    """Last-resort finder: serves standard-library modules that NVDA's frozen build left out."""

    def __init__(self, zip_path):
        self.zip_path = zip_path
        self._importers = {}

    def _importer(self, sub):
        imp = self._importers.get(sub)
        if imp is None:
            path = self.zip_path if not sub else self.zip_path + os.sep + sub.replace(".", os.sep)
            try:
                imp = zipimport.zipimporter(path)
            except zipimport.ZipImportError:
                imp = False
            self._importers[sub] = imp
        return imp

    def find_spec(self, fullname, path=None, target=None):
        parent = fullname.rpartition(".")[0]
        imp = self._importer(parent)
        if not imp:
            return None
        try:
            spec = imp.find_spec(fullname)
        except Exception:
            return None
        return spec


# Two ONNX Runtime threads per graph were fastest on laptop processors; more threads mostly wait on each other.
ORT_THREADS = 2

_done = False


def setup():
    global _done
    if _done:
        return
    if not os.path.isdir(LIB_DIR):
        raise RuntimeError(
            "Hima TTS needs 64-bit NVDA 2026.1 or later (this NVDA runs %s)." % PY_TAG)
    if LIB_DIR not in sys.path:
        sys.path.append(LIB_DIR)
    capi = os.path.join(LIB_DIR, "onnxruntime", "capi")
    if os.path.isdir(capi) and hasattr(os, "add_dll_directory"):
        # ONNX Runtime needs the Microsoft C++ runtime; the add-on carries a copy next to it.
        os.add_dll_directory(capi)
    stdlib_zip = os.path.join(LIB_DIR, "stdlib.zip")
    if os.path.isfile(stdlib_zip) and not any(isinstance(f, _StdlibFallback) for f in sys.meta_path):
        sys.meta_path.append(_StdlibFallback(stdlib_zip))
    # NumPy only does light work here (the model runs in ONNX Runtime): keep its BLAS to one thread.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _done = True
