"""Text side of the Hima voice: cut text into pieces the model reads well, normalise them and turn them into token ids."""
import re

from .text.normalize import normalize as _normalize

MAX_CHARS = 200          # the model was trained on sentences; longer pieces are cut at commas, then at spaces

_SENT_END = re.compile(r"(?<=[.!?।॥])\s+")
_CLAUSE = re.compile(r"(?<=[,;:])\s+")
_WS = re.compile(r"\s+")
# Characters that carry no sound on their own; a piece made only of these is skipped.
_SPEAKABLE = re.compile(r"[0-9A-Za-zऀ-෿À-ɏ]")


def _pack(parts, limit):
    out = []
    for p in parts:
        if out and len(out[-1]) + len(p) + 1 <= limit:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def _cut_long(piece, limit):
    if len(piece) <= limit:
        return [piece]
    out = []
    for c in _pack([x for x in _CLAUSE.split(piece) if x], limit):
        while len(c) > limit:
            cut = c.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            out.append(c[:cut].strip())
            c = c[cut:].strip()
        if c:
            out.append(c)
    return out


def split_text(text, limit=MAX_CHARS):
    text = _WS.sub(" ", text).strip()
    if not text:
        return []
    pieces = []
    for s in _pack([p for p in _SENT_END.split(text) if p.strip()], limit):
        pieces.extend(_cut_long(s, limit))
    return [p for p in pieces if p]


class Frontend:
    def __init__(self, tokenizer_path, language="hi"):
        import sentencepiece as spm
        with open(tokenizer_path, "rb") as f:
            proto = f.read()                    # loading from bytes avoids path encoding problems on Windows
        self.sp = spm.SentencePieceProcessor()
        self.sp.LoadFromSerializedProto(proto)
        self.language = language

    def normalize(self, piece):
        try:
            return _normalize(piece, language=self.language)
        except Exception:
            # The normaliser refuses ambiguous dates and amounts; read the text as written instead.
            return piece

    def encode(self, piece):
        """-> (normalised text, token ids); ids is empty when there is nothing to say."""
        norm = self.normalize(piece).strip()
        if not norm or not _SPEAKABLE.search(norm):
            return norm, []
        return norm, self.sp.encode(norm)
