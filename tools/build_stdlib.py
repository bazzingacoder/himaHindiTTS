"""Build stdlib.zip (compiled .pyc, legacy layout) from the running interpreter's pure-Python standard library."""
import compileall, os, shutil, sys, sysconfig, tempfile, zipfile
out = sys.argv[1]
src = sysconfig.get_paths()["stdlib"]
SKIP_TOP = {"test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "venv", "pydoc_data", "site-packages",
            "dist-packages", "__pycache__", "distutils", "turtle.py", "_pyrepl", "sqlite3", "curses", "dbm", "msilib",
            "wsgiref", "xmlrpc", "unittest", "multiprocessing", "asyncio", "email", "http", "html", "xml", "urllib",
            "lib-dynload", "antigravity.py", "this.py", "pydoc.py", "doctest.py", "pdb.py", "mailbox.py", "imaplib.py",
            "smtplib.py", "ftplib.py", "nntplib.py", "telnetlib.py", "turtle.py", "config"}
SKIP_PATHS = {os.path.join("concurrent", "futures", "process.py")}
tmp = tempfile.mkdtemp()
for name in os.listdir(src):
    if name in SKIP_TOP or name.startswith("config-") or name.startswith("_sysconfigdata") or name.startswith("site"):
        continue
    p = os.path.join(src, name)
    if os.path.isdir(p):
        shutil.copytree(p, os.path.join(tmp, name), ignore=shutil.ignore_patterns("__pycache__", "tests", "test", "*.so"))
    elif name.endswith(".py"):
        shutil.copy(p, tmp)
for rel in SKIP_PATHS:
    f = os.path.join(tmp, rel)
    if os.path.exists(f): os.remove(f)
compileall.compile_dir(tmp, quiet=2, legacy=True, optimize=0)
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(tmp):
        for f in files:
            if f.endswith(".pyc"):
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, tmp)); n += 1
print(out, n, "modules", os.path.getsize(out) // 1024, "KB")
