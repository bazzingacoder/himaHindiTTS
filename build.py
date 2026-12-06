"""Rebuild the Hima Hindi NVDA add-on (.nvda-addon) from the published model.

The repository already holds the built files (see pack.py); use this to regenerate them from the original release.

    pip install -r requirements-build.txt
    python build.py                       # downloads the model from Hugging Face
    python build.py --model-dir PATH      # or use a local copy of Prahaladha/hima-tts-nano-hi-mlx-fp16

Steps: fetch the model -> build ONNX graphs (backbone, flow head, streaming codec) -> 8-bit weights for the speech
model -> fetch the Windows libraries (NumPy, SentencePiece, ONNX Runtime, MSVC runtime) -> stdlib fallback ->
zip everything into dist/HimaHindi-<version>.nvda-addon.

Run it with Python 3.13 (the Python inside NVDA 2026.1+), or pass --python313 with the path of a Python 3.13: the
standard-library fallback is compiled for that version.
"""
import argparse
import configparser
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))

MODEL_REPO = "Prahaladha/hima-tts-nano-hi-mlx-fp16"
MODEL_REVISION = "6f0af56154723152895778dd7870f0ecb3644fb2"   # the revision this add-on was built and tested with
MODEL_FILES = ["voices/model.safetensors", "voices/voices.json", "voices/voices.safetensors", "codec.safetensors",
               "tokenizer.model", "text/normalize.py", "text/indic_languages.py"]
# Windows libraries bundled in the add-on (64-bit Python 3.13, as in NVDA 2026.1 and later)
WHEELS = ["numpy==2.5.5", "sentencepiece==0.2.3", "onnxruntime==1.32.0"]
MSVC_RUNTIME = "msvc-runtime==14.51.36231"
MSVC_DLLS = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
EMBED_KEYS = ["text_embed.weight", "text_up.weight", "spk_in.weight", "spk_in.bias", "head_voice.weight", "bos_text",
              "bos_frame", "frame_in.weight", "ref_in.weight", "ref_tag", "emb_mean", "emb_std", "out_eos.weight",
              "out_eos.bias"]
CODEC_PREFIXES = ("mimi.decoder.", "mimi.decoder_transformer.", "mimi.quantizer.output_proj", "mimi.upsample.")


def log(msg):
    print("==> " + msg, flush=True)


def fetch_model(model_dir, cache):
    if model_dir:
        missing = [f for f in MODEL_FILES if not os.path.isfile(os.path.join(model_dir, f))]
        if missing:
            sys.exit("Missing in %s: %s" % (model_dir, ", ".join(missing)))
        return model_dir
    from huggingface_hub import hf_hub_download
    dest = os.path.join(cache, "model")
    for f in MODEL_FILES:
        hf_hub_download(MODEL_REPO, f, revision=MODEL_REVISION, local_dir=dest)
    return dest


def copy_text_normaliser(model_dir, hima_dir):
    out = os.path.join(hima_dir, "text")
    os.makedirs(out, exist_ok=True)
    for f in ("normalize.py", "indic_languages.py"):
        shutil.copy(os.path.join(model_dir, "text", f), os.path.join(out, f))
    p = os.path.join(out, "normalize.py")
    s = open(p, encoding="utf-8").read()
    # argparse is only used by the command-line entry point, and NVDA's frozen Python may not carry it.
    s = s.replace("import argparse\n", "", 1)
    s = s.replace('if __name__ == "__main__":\n    parser = argparse',
                  'if __name__ == "__main__":\n    import argparse\n    parser = argparse', 1)
    open(p, "w", encoding="utf-8").write(s)
    with open(os.path.join(out, "__init__.py"), "w", encoding="utf-8") as f:
        f.write('"""Text normaliser from Prahaladha/hima-tts-nano-hi (numbers, dates and amounts to words)."""\n')


def build_data(model_dir, data_dir, work):
    import numpy as np
    import onnx
    from safetensors.numpy import save_file
    import hima_numpy as E
    from build_graphs import build_backbone, build_flow
    from build_codec import build_codec
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization import matmul_nbits_quantizer as mq

    os.makedirs(data_dir, exist_ok=True)
    W = E.load_safetensors(os.path.join(model_dir, "voices", "model.safetensors"))
    save_file({k: np.ascontiguousarray(W[k]) for k in EMBED_KEYS}, os.path.join(data_dir, "embed.safetensors"))
    m = E.SpeechModel(W)

    log("backbone: ONNX graph, 8-bit weights (dynamic int8, per channel)")
    fp = os.path.join(work, "backbone_fp32.onnx")
    onnx.save(build_backbone(m), fp)
    quantize_dynamic(fp, os.path.join(data_dir, "backbone.onnx"), weight_type=QuantType.QInt8, per_channel=True)

    log("flow head: ONNX graph, 8-bit weights (MatMulNBits)")
    q = mq.MatMulNBitsQuantizer(build_flow(m), algo_config=mq.DefaultWeightOnlyQuantConfig(
        block_size=32, is_symmetric=True, accuracy_level=4, bits=8))
    q.process()
    onnx.save(q.model.model, os.path.join(data_dir, "flow.onnx"))

    log("codec: streaming ONNX graph (full precision)")
    C = E.load_safetensors(os.path.join(model_dir, "codec.safetensors"))
    C = {k: v for k, v in C.items() if k.startswith(CODEC_PREFIXES)}
    onnx.save(build_codec(C), os.path.join(data_dir, "codec.onnx"))

    for f in ("voices/voices.json", "voices/voices.safetensors", "tokenizer.model"):
        shutil.copy(os.path.join(model_dir, f), os.path.join(data_dir, os.path.basename(f)))


def fetch_libraries(lib_dir, work, python313):
    log("Windows libraries: " + ", ".join(WHEELS + [MSVC_RUNTIME]))
    wheels = os.path.join(work, "wheels")
    os.makedirs(wheels, exist_ok=True)
    subprocess.check_call([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                           "--platform", "win_amd64", "--python-version", "3.13", "-d", wheels, "-q"]
                          + WHEELS + [MSVC_RUNTIME])
    os.makedirs(lib_dir, exist_ok=True)
    for w in glob.glob(os.path.join(wheels, "*.whl")):
        if os.path.basename(w).startswith("msvc_runtime"):
            continue
        with zipfile.ZipFile(w) as z:
            z.extractall(lib_dir)
    ort = os.path.join(lib_dir, "onnxruntime")
    for d in ("tools", "transformers", "quantization", "datasets"):
        shutil.rmtree(os.path.join(ort, d), ignore_errors=True)
    # the Python extension has ONNX Runtime built in; the separate C API library is not needed
    os.remove(os.path.join(ort, "capi", "onnxruntime.dll"))
    for root, dirs, files in os.walk(lib_dir):
        for d in [d for d in dirs if d in ("tests", "__pycache__")]:
            shutil.rmtree(os.path.join(root, d))
            dirs.remove(d)
        for f in files:
            if f.endswith(".pyi"):
                os.remove(os.path.join(root, f))
    (msvc,) = glob.glob(os.path.join(wheels, "msvc_runtime-*.whl"))
    with zipfile.ZipFile(msvc) as z:
        for n in z.namelist():
            if "/Scripts/" in n and os.path.basename(n) in MSVC_DLLS:
                with open(os.path.join(ort, "capi", os.path.basename(n)), "wb") as f:
                    f.write(z.read(n))
    log("standard-library fallback (compiled with %s)" % python313)
    subprocess.check_call([python313, os.path.join(ROOT, "tools", "build_stdlib.py"), os.path.join(lib_dir, "stdlib.zip")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", help="local copy of %s (default: download)" % MODEL_REPO)
    ap.add_argument("--python313", default=sys.executable, help="a Python 3.13 interpreter (default: this one)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist"))
    args = ap.parse_args()
    v = subprocess.check_output([args.python313, "-c", "import sys; print(sys.version_info[:2])"], text=True).strip()
    if v != "(3, 13)":
        sys.exit("The standard-library fallback must be compiled by Python 3.13 (got %s). Use --python313." % v)

    work = tempfile.mkdtemp(prefix="hima-build-")
    stage = os.path.join(work, "addon")
    # start from the driver code only: model files, libraries and the normaliser are rebuilt below
    shutil.copytree(os.path.join(ROOT, "addon"), stage, ignore=shutil.ignore_patterns("__pycache__", "data", "lib", "text"))
    hima = os.path.join(stage, "synthDrivers", "himaHindi")

    log("model: " + (args.model_dir or "%s@%s" % (MODEL_REPO, MODEL_REVISION[:7])))
    model_dir = fetch_model(args.model_dir, work)
    copy_text_normaliser(model_dir, hima)
    build_data(model_dir, os.path.join(hima, "data"), work)
    fetch_libraries(os.path.join(hima, "lib", "py313_x64"), work, args.python313)

    cp = configparser.ConfigParser()
    with open(os.path.join(stage, "manifest.ini"), encoding="utf-8") as f:
        cp.read_string("[m]\n" + f.read())
    version = cp["m"]["version"].strip()
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "HimaHindi-%s.nvda-addon" % version)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, _, files in os.walk(stage):
            for f in sorted(files):
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, stage))
    shutil.rmtree(work, ignore_errors=True)
    log("done: %s (%d MB)" % (out, os.path.getsize(out) // (1 << 20)))


if __name__ == "__main__":
    main()
