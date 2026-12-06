# Hima Hindi voice for NVDA

An offline Hindi speech synthesizer add-on for the [NVDA](https://www.nvaccess.org/) screen reader. Six voices read Hindi and English, and numbers, dates, times and amounts are spoken as Hindi words. Speech is generated on your own computer: users need no internet connection, no Python and no other software, only the add-on file.

Powered by [Hima TTS nano (hima-tts-nano-hi)](https://huggingface.co/Prahaladha/hima-tts-nano-hi) by Prahaladha: a 62-million-parameter Hindi text-to-speech model (Hindi and English), https://huggingface.co/Prahaladha/hima-tts-nano-hi.

A Telugu version of this add-on is at [bazzingacoder/himaTTS](https://github.com/bazzingacoder/himaTTS); the two can be installed side by side.

## Install and use

1. Download `HimaHindi-<version>.nvda-addon` from the [Releases](https://github.com/bazzingacoder/himaHindiTTS/releases) page, or make it yourself with `python pack.py` (see below).
2. Open the file to install it in NVDA, and restart NVDA when asked.
3. Press <kbd>NVDA</kbd>+<kbd>Control</kbd>+<kbd>S</kbd>, choose **Hima Hindi (offline)** and press <kbd>Enter</kbd>.
4. Press <kbd>NVDA</kbd>+<kbd>Control</kbd>+<kbd>V</kbd> to choose a voice and set rate, rate boost, pitch and volume.

**Requirements:** NVDA 2026.1 or later (64-bit), on 64-bit Windows 10 or 11. 32-bit NVDA 2025.x is not supported.

**Voices:** Meera (female, the default), Sneha (female), Nandini (female), Siddharth (male), Ishaan (male), Nikhil (male).

## Features

- Works like any other NVDA voice: say all, cursor and focus reading, indexing, and instant stop when you press a key.
- Rate (half speed to 2.5 times; up to 5 times with rate boost), pitch and volume, including NVDA's pitch change for capital letters.
- Speech is generated while it plays, so the first sound comes after about two frames (0.16 seconds) of speech have been made.
- Short phrases heard often, like control names, are kept in memory and then speak at once.

## How it works

The add-on is an NVDA synthesizer driver (`addon/synthDrivers/himaHindi`). It runs the model with ONNX Runtime inside NVDA, using its own bundled copies of ONNX Runtime, NumPy and SentencePiece.

| Part | Where | Notes |
| --- | --- | --- |
| Text normalising and tokenizing | `frontend.py` | Splits text into sentences of at most 200 characters, spells out numbers and dates (the model author's normaliser), then SentencePiece |
| Speech model | `ortengine.py`, `backbone.onnx`, `flow.onnx` | 12-layer transformer with a key-value cache, and a flow-matching head (4 Euler steps, classifier-free guidance 1.25). 8-bit weights |
| Audio decoder | `ortengine.py`, `codec.onnx` | Streaming Mimi-style codec: 12.5 latent frames per second to 24 kHz audio, decoded block by block with its state carried over. Full precision |
| Playback | `__init__.py` | A generator thread and an audio thread work in parallel; NVDA's Sonic library changes speed and pitch |
| Windows tuning | `_winperf.py` | Opts NVDA out of Windows power throttling so speech is not moved to slow efficiency cores |

The ONNX graphs are built from the model's published weights by `tools/build_graphs.py` and `tools/build_codec.py`, written with `onnx.helper` (no PyTorch needed). `tools/hima_numpy.py` is a plain NumPy version of the whole model, used by the build to read the weights; it was checked against the author's MLX code, and the ONNX graphs were checked against it.

On a low-power laptop processor (Intel Core 7 150U) the add-on makes 80 ms of speech in about 21 ms.

## Make the add-on file

Everything the add-on needs is in this repository: the driver code, the model files (converted to ONNX), and the Windows libraries it bundles (ONNX Runtime, NumPy, SentencePiece and the Microsoft C++ runtime). To pack it into an installable file you need only Python 3, with no other packages:

```bash
python pack.py
```

The add-on is written to `dist/HimaHindi-<version>.nvda-addon` (about 110 MB).

### Rebuild from the original model

`build.py` regenerates the model files and libraries from scratch: it downloads the model from Hugging Face (the revision the add-on was tested with), builds the ONNX graphs, fetches the Windows libraries and packs the add-on. It runs on Windows, macOS or Linux.

```bash
pip install -r requirements-build.txt
python build.py                                   # needs Python 3.13
python build.py --model-dir path/to/hima-tts-nano-hi-mlx-fp16   # use a model you already downloaded
python build.py --python313 path/to/python3.13    # if your default Python is not 3.13
```

Python 3.13 is needed because the add-on carries a small fallback of standard-library modules compiled for NVDA's Python; NVDA's own build leaves out modules that NumPy and ONNX Runtime import.

## Repository layout

```
addon/                          the complete add-on, exactly as installed
  manifest.ini                  name, author, version, description
  doc/en/readme.html            help page shown in NVDA's add-on store
  synthDrivers/himaHindi/       the synthesizer driver
    __init__.py                 NVDA driver: settings, speech queue, generator and audio threads
    ortengine.py                speech model and codec on ONNX Runtime
    frontend.py                 text splitting, normalising, tokenizing
    data/                       model files: backbone.onnx, flow.onnx, codec.onnx, embeddings, voices, tokenizer
    text/                       Hindi text normaliser from the model's author
    lib/py313_x64/              bundled Windows libraries for NVDA's 64-bit Python 3.13
pack.py                         packs addon/ into dist/HimaHindi-<version>.nvda-addon
build.py                        rebuilds data/, lib/ and text/ from the original Hugging Face release
tools/                          ONNX graph builders, NumPy reference model, stdlib fallback builder
```

## Troubleshooting

- **The voice is missing from the synthesizer list:** check that NVDA is version 2026.1 or later; the add-on needs 64-bit NVDA.
- **Speech is slow or breaks up:** set NVDA's log level to Debug, use the voice for a minute, and look in the log (<kbd>NVDA</kbd>+<kbd>F1</kbd>) for lines starting with `Hima:`. They show how long each phrase took to generate.

## Version history

- **1.0.0:** first release, using the same engine as Hima Telugu voice 1.1.3 (ONNX Runtime with 8-bit weights, parallel audio decoding, no Windows power throttling).

## Licence

The add-on code is released under the GNU General Public License, version 2 or later, like NVDA; see [LICENSE.md](LICENSE.md). The model files in `addon/synthDrivers/himaHindi/data/` and the text normaliser in `addon/synthDrivers/himaHindi/text/` come from [Prahaladha/hima-tts-nano-hi](https://huggingface.co/Prahaladha/hima-tts-nano-hi) and keep the licence their author gives there. The bundled libraries in `addon/synthDrivers/himaHindi/lib/` keep their own licences, included with each of them.

Author: Bazzinga
