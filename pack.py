"""Pack the add-on folder into dist/HimaHindi-<version>.nvda-addon.

The addon/ folder in this repository is complete (driver code, model files, bundled libraries), so this needs only
Python 3 and no other packages:  python pack.py
To rebuild the model files and libraries from the original Hugging Face release instead, use build.py.
"""
import os
import re
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
ADDON = os.path.join(ROOT, "addon")

with open(os.path.join(ADDON, "manifest.ini"), encoding="utf-8") as f:
    version = re.search(r"^version\s*=\s*(\S+)", f.read(), re.M).group(1)
os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
out = os.path.join(ROOT, "dist", "HimaHindi-%s.nvda-addon" % version)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for root, dirs, files in os.walk(ADDON):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith(".pyc"):
                continue
            path = os.path.join(root, name)
            z.write(path, os.path.relpath(path, ADDON))
print("%s (%d MB)" % (out, os.path.getsize(out) // (1 << 20)))
