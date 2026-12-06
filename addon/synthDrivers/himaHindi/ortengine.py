"""Hima TTS (Hindi) inference with ONNX Runtime.

Three graphs, built from the original weights:
  backbone.onnx  12-layer transformer with a KV cache (8-bit weights)
  flow.onnx      flow-matching head, 4 Euler steps + guidance, unrolled (8-bit weights)
  codec.onnx     streaming Mimi-style decoder, 32-d latents at 12.5 Hz -> 24 kHz audio (full precision)
The small embedding tables live in embed.safetensors and are applied with NumPy.
"""
import json
import math
import os
import struct

import numpy as np

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 1920
F32 = np.float32
VOCAB = 16000
REF_FRAMES = 62
GUIDANCE_TEMPERATURE = 0.3
MAX_POS = 1020            # rotary table length of the backbone


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        raw = f.read()
    dt = {"F16": np.float16, "F32": np.float32}
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        t = dt[v["dtype"]]
        out[k] = np.frombuffer(raw, dtype=t, count=(b - a) // np.dtype(t).itemsize, offset=a).reshape(v["shape"])
    return out


def _session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Idle worker threads must not spin: NVDA shares the processor with the application being read.
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


class SpeechModel:
    def __init__(self, data_dir, threads=2):
        W = load_safetensors(os.path.join(data_dir, "embed.safetensors"))
        g = lambda k: np.ascontiguousarray(W[k].astype(F32))
        self.text_embed = W["text_embed.weight"]
        self.text_upT = g("text_up.weight").T.copy()
        self.spk_inT, self.spk_in_b = g("spk_in.weight").T.copy(), g("spk_in.bias")
        self.head_voiceT = g("head_voice.weight").T.copy()
        self.bos_text = g("bos_text")
        self.frame_inT = g("frame_in.weight").T.copy()
        self.bos_in = (g("bos_frame") @ self.frame_inT).astype(F32)
        self.ref_inT = g("ref_in.weight").T.copy()
        self.ref_tag = g("ref_tag")
        self.emb_mean, self.emb_std = g("emb_mean"), g("emb_std")
        self.eos_w, self.eos_b = g("out_eos.weight")[0], float(g("out_eos.bias")[0])
        self.blank_row = (self.text_embed[VOCAB].astype(F32) @ self.text_upT).astype(F32)
        hd = 64
        inv = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        f = np.outer(np.arange(1024, dtype=np.float64), inv)
        self.cos, self.sin = np.cos(f).astype(F32), np.sin(f).astype(F32)
        self.bb = _session(os.path.join(data_dir, "backbone.onnx"), threads)
        self.flow = _session(os.path.join(data_dir, "flow.onnx"), threads)

    def prefix(self, ids, spk, ref):
        ids = np.asarray(ids, np.int64)
        t = self.text_embed[ids].astype(F32) @ self.text_upT
        tb = np.broadcast_to(self.blank_row, t.shape)
        spk = np.asarray(spk, F32)
        vrow = (spk @ self.spk_inT + self.spk_in_b)[None]
        head = (spk @ self.head_voiceT).astype(F32)
        r = (np.asarray(ref, F32)[:REF_FRAMES] - self.emb_mean) / self.emb_std
        rr = r @ self.ref_inT + self.ref_tag
        bt, bi = self.bos_text[None], self.bos_in[None]
        row0 = np.concatenate([bt, t, vrow, rr, bi], 0)
        row1 = np.concatenate([bt, tb, vrow, rr, bi], 0)
        return np.ascontiguousarray(np.stack([row0, row1], 0), dtype=F32), head

    def _bb(self, x, kc, vc, L):
        T = x.shape[1]
        if T == 1:
            mask = np.zeros((1, L + 1), F32)
        else:
            mask = np.where(np.arange(L + T)[None, :] <= (L + np.arange(T))[:, None], 0.0, -1e4).astype(F32)
        h, nk, nv = self.bb.run(None, {"x": x, "past_k": kc[:L], "past_v": vc[:L],
                                       "cos": self.cos[L:L + T], "sin": self.sin[L:L + T], "mask": mask})
        kc[L:L + T] = nk
        vc[L:L + T] = nv
        return h

    def generate(self, ids, spk, ref, max_frames, rng, cancel=None):
        """Yields raw-scale latent frames [32], one at a time (CFG, guidance and sampling inside the graphs)."""
        x0, head = self.prefix(ids, spk, ref)
        P = x0.shape[1]
        max_frames = max(1, min(max_frames, MAX_POS - P - 1))
        n = P + max_frames + 1
        kc = np.empty((n, 12, 2, 9, 64), F32)
        vc = np.empty((n, 12, 2, 9, 64), F32)
        z = self._bb(x0, kc, vc, 0)
        L = P
        sq = F32(math.sqrt(GUIDANCE_TEMPERATURE))
        for _ in range(max_frames):
            if float(z[0] @ self.eos_w) + self.eos_b > -1.0 or (cancel is not None and cancel()):
                return
            noise = (rng.standard_normal((1, 32)).astype(F32) * sq)
            xg, nxt = self.flow.run(None, {"z": z, "head": head, "noise": noise})
            yield xg[0] * self.emb_std + self.emb_mean
            z = self._bb(np.ascontiguousarray(np.broadcast_to(nxt[None], (2, 1, 576))), kc, vc, L)
            L += 1


class CodecStream:
    """Decodes latent blocks one after another; the graph's carried state makes this equal to a full-clip decode."""
    _freqs = np.exp(np.arange(32, dtype=np.float64) * (-math.log(10000.0) * 2 / 64))

    def __init__(self, sess):
        self.sess = sess
        self.names = [o.name for o in sess.get_outputs()]
        z = lambda *s: np.zeros(s, F32)
        self.st = {"prev_x": z(1, 512), "k0": z(8, 0, 64), "v0": z(8, 0, 64), "k1": z(8, 0, 64), "v1": z(8, 0, 64),
                   "s_c0": z(1, 512, 6), "s_cl": z(1, 64, 2)}
        for i, (co, s, ci) in enumerate(((256, 6, 256), (128, 5, 128), (64, 4, 64))):
            self.st["s_tr%d" % i] = z(1, co, s)
            self.st["s_r%d" % i] = z(1, ci, 2)
        self.pos = 0

    def decode(self, lat):
        lat = np.ascontiguousarray(lat, F32)
        N = lat.shape[0] * 16
        Lc = self.st["k0"].shape[1]
        ang = np.arange(self.pos, self.pos + N, dtype=np.float64)[:, None] * self._freqs[None]
        qi = np.arange(N)[:, None] + Lc
        kj = np.arange(Lc + N)[None, :]
        feed = dict(self.st)
        feed.update(lat=lat, cos=np.cos(ang).astype(F32), sin=np.sin(ang).astype(F32),
                    mask=np.where((kj <= qi) & (qi - kj < 250), 0.0, -1e9).astype(F32))
        out = dict(zip(self.names, self.sess.run(None, feed)))
        for k in self.st:
            if k + "_o" in out:
                self.st[k] = out[k + "_o"]
            else:
                self.st[k] = np.ascontiguousarray(out[k + "o"][:, -249:])
        self.pos += N
        return out["audio"]


class HimaEngine:
    def __init__(self, data_dir, threads=2):
        self.model = SpeechModel(data_dir, threads)
        self.codec_sess = _session(os.path.join(data_dir, "codec.onnx"), threads)
        vw = load_safetensors(os.path.join(data_dir, "voices.safetensors"))
        with open(os.path.join(data_dir, "voices.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.voices = [(v["name"], v["gender"]) for v in meta["voices"]]
        self._vec = {n: vw["vec_" + n].astype(F32) for n, _ in self.voices}
        self._ref = {n: vw["ref_" + n].astype(F32) for n, _ in self.voices}

    @staticmethod
    def frame_limit(norm_text):
        letters = sum(ch.isalnum() or 0x0900 <= ord(ch) <= 0x0D7F for ch in norm_text)
        return int(np.ceil((2.0 * 0.092 * letters + 1.0) * 12.5))

    def frames(self, ids, voice, max_frames, seed=None, cancel=None):
        rng = np.random.default_rng(seed)
        return self.model.generate(ids, self._vec[voice], self._ref[voice], max_frames, rng, cancel)

    def codec(self):
        return CodecStream(self.codec_sess)

    def warm_up(self):
        """One short run so the first real phrase does not pay for ONNX Runtime's lazy initialisation."""
        voice = self.voices[0][0]
        c = self.codec()
        fr = list(self.frames([100, 200, 300], voice, 3, seed=0))
        if fr:
            c.decode(np.stack(fr))
