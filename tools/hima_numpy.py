"""Hima TTS (Telugu) reference inference in pure NumPy (used by the build to read the weights; add-on 1.0 ran on it).

A NumPy port of the MLX release of Prahaladha/hima-tts-nano-te (speech model + Mimi-style codec decoder),
so it runs inside NVDA on Windows with no PyTorch, MLX or ONNX Runtime.

    eng = HimaEngine(data_dir)
    for chunk in eng.stream(text_ids, voice="Bhavana"):   # float32 audio blocks at 24 kHz
        ...
"""
import json
import math
import os
import struct

import numpy as np

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 1920          # 12.5 frames per second
NEG = -1e4
F32 = np.float32

CFG = dict(vocab_size=16000, d_model=576, n_heads=9, latent_dim=32, flow_dim=512, flow_depth=6,
           rope_theta=10000.0, ref_frames=62, n_layers=12)
SAMPLER = dict(guidance=1.25, flow_steps=4, temperature=0.3, max_frames=375)


# ---------------------------------------------------------------------------------------------------------------
# safetensors reader (no extra package needed)
_DT = {"F16": np.float16, "F32": np.float32, "BF16": None, "I32": np.int32, "I64": np.int64}


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        raw = f.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        dt = _DT[v["dtype"]]
        out[k] = np.frombuffer(raw, dtype=dt, count=(b - a) // np.dtype(dt).itemsize, offset=a).reshape(v["shape"])
    return out


# ---------------------------------------------------------------------------------------------------------------
# small ops
def layer_norm(x, w=None, b=None, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    xc = x - m
    v = (xc * xc).mean(-1, keepdims=True)
    y = xc / np.sqrt(v + eps)
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y


def rms_norm(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def flow_rms(x, alpha, eps=1e-5):
    var = x.var(-1, keepdims=True, ddof=1)
    return x * (alpha / np.sqrt(var + eps))


def silu(x):
    return x / (1.0 + np.exp(-x))


_GC = F32(math.sqrt(2.0 / math.pi))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(_GC * (x + F32(0.044715) * x * x * x)))


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def rope_interleaved(x, cos, sin):
    """x [..., T, D] with interleaved pairs; cos/sin [T, D/2]."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# ---------------------------------------------------------------------------------------------------------------
class SpeechModel:
    def __init__(self, W):
        g = lambda k: np.ascontiguousarray(W[k].astype(F32))
        c = CFG
        self.d = c["d_model"]
        self.H = c["n_heads"]
        self.hd = self.d // self.H
        self.text_embed = W["text_embed.weight"]            # kept fp16; rows gathered then cast
        self.text_upT = g("text_up.weight").T.copy()
        self.spk_inT, self.spk_in_b = g("spk_in.weight").T.copy(), g("spk_in.bias")
        self.head_voiceT = g("head_voice.weight").T.copy()
        self.bos_text = g("bos_text")
        self.bos_frame = g("bos_frame")
        self.frame_inT = g("frame_in.weight").T.copy()
        self.ref_inT = g("ref_in.weight").T.copy()
        self.ref_tag = g("ref_tag")
        self.emb_mean, self.emb_std = g("emb_mean"), g("emb_std")
        self.eos_w, self.eos_b = g("out_eos.weight")[0], g("out_eos.bias")[0]
        names = [f"backbone.begin.{i}" for i in range(2)] + [f"backbone.middle.{i}" for i in range(8)] + \
                [f"backbone.end.{i}" for i in range(2)]
        self.layers = []
        for p in names:
            qkv = np.concatenate([g(p + ".q.weight"), g(p + ".k.weight"), g(p + ".v.weight")], 0).T.copy()
            self.layers.append(dict(
                n1w=g(p + ".norm1.weight"), n1b=g(p + ".norm1.bias"), n2w=g(p + ".norm2.weight"), n2b=g(p + ".norm2.bias"),
                qkv=qkv, oT=g(p + ".o.weight").T.copy(), qn=g(p + ".qn.w"), kn=g(p + ".kn.w"),
                ff1=g(p + ".ff1.weight").T.copy(), ff2=g(p + ".ff2.weight").T.copy(), ls1=g(p + ".ls1"), ls2=g(p + ".ls2")))
        self.on_w, self.on_b = g("backbone.out_norm.weight"), g("backbone.out_norm.bias")
        inv = 1.0 / (c["rope_theta"] ** (np.arange(0, self.hd, 2, dtype=F32) / self.hd))
        f = np.outer(np.arange(1024, dtype=F32), inv)
        self.cos, self.sin = np.cos(f).astype(F32), np.sin(f).astype(F32)
        # flow head
        fp = "flow_net."
        self.f_inT, self.f_in_b = g(fp + "input_proj.weight").T.copy(), g(fp + "input_proj.bias")
        self.f_condT, self.f_cond_b = g(fp + "cond_embed.weight").T.copy(), g(fp + "cond_embed.bias")
        self.f_blocks = []
        for i in range(c["flow_depth"]):
            p = fp + f"res_blocks.{i}."
            self.f_blocks.append(dict(
                lnw=g(p + "in_ln.weight"), lnb=g(p + "in_ln.bias"),
                m0=g(p + "mlp.0.weight").T.copy(), m0b=g(p + "mlp.0.bias"),
                m2=g(p + "mlp.2.weight").T.copy(), m2b=g(p + "mlp.2.bias"),
                ada=g(p + "adaLN_modulation.1.weight").T.copy(), adab=g(p + "adaLN_modulation.1.bias")))
        # all adaLN projections of one step in one matmul
        self.f_ada_all = np.concatenate([b["ada"] for b in self.f_blocks] + [g(fp + "final_layer.adaLN_modulation.1.weight").T], 1).copy()
        self.f_ada_all_b = np.concatenate([b["adab"] for b in self.f_blocks] + [g(fp + "final_layer.adaLN_modulation.1.bias")])
        self.f_outT, self.f_out_b = g(fp + "final_layer.linear.weight").T.copy(), g(fp + "final_layer.linear.bias")

        # time embeddings for the fixed Euler grid are constants: precompute them
        def temb(j, tval):
            p = fp + f"time_embed.{j}."
            freqs = g(p + "freqs")
            a = np.array([[tval]], F32) * freqs[None]
            e = np.concatenate([np.cos(a), np.sin(a)], -1)
            h = silu(e @ g(p + "mlp.0.weight").T + g(p + "mlp.0.bias")) @ g(p + "mlp.2.weight").T + g(p + "mlp.2.bias")
            return flow_rms(h, g(p + "mlp.3.alpha"))[0]
        self._temb = temb
        self._tcache = {}

    def time_vec(self, steps):
        if steps not in self._tcache:
            vs = []
            for i in range(steps):
                s, t = i / steps, (i + 1) / steps
                vs.append(((self._temb(0, s) + self._temb(1, t)) / 2.0).astype(F32))
            self._tcache[steps] = vs
        return self._tcache[steps]

    # -- backbone with a KV cache ------------------------------------------------------------------
    def new_cache(self, n):
        return [(np.zeros((2, self.H, n, self.hd), F32), np.zeros((2, self.H, n, self.hd), F32)) for _ in self.layers]

    def backbone(self, x, pos, cache):
        """x [2, T, d] placed at positions pos..pos+T-1. Returns normed states [2, T, d]."""
        B, T, d = x.shape
        H, hd = self.H, self.hd
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        end = pos + T
        if T > 1:
            mask = np.where(np.arange(end)[None, :] <= (pos + np.arange(T))[:, None], 0.0, NEG).astype(F32)
        else:
            mask = None
        scale = F32(hd ** -0.5)
        for L, (kc, vc) in zip(self.layers, cache):
            h = layer_norm(x, L["n1w"], L["n1b"])
            qkv = (h.reshape(B * T, d) @ L["qkv"]).reshape(B, T, 3, H, hd)
            q = rms_norm(qkv[:, :, 0], L["qn"]).transpose(0, 2, 1, 3)
            k = rms_norm(qkv[:, :, 1], L["kn"]).transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            q, k = rope_interleaved(q, cos, sin), rope_interleaved(k, cos, sin)
            kc[:, :, pos:end] = k
            vc[:, :, pos:end] = v
            s = (q @ kc[:, :, :end].transpose(0, 1, 3, 2)) * scale         # [B, H, T, end]
            if mask is not None:
                s = s + mask
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(-1, keepdims=True)
            y = (p @ vc[:, :, :end]).transpose(0, 2, 1, 3).reshape(B * T, d)
            x = x + L["ls1"] * (y @ L["oT"]).reshape(B, T, d)
            h2 = layer_norm(x, L["n2w"], L["n2b"]).reshape(B * T, d)
            x = x + L["ls2"] * (gelu_tanh(h2 @ L["ff1"]) @ L["ff2"]).reshape(B, T, d)
        return layer_norm(x, self.on_w, self.on_b)

    # -- flow head --------------------------------------------------------------------------------
    def flow(self, cond, noise, steps):
        """cond [2, d]; noise [32] (shared by both rows) -> [2, 32]."""
        c_emb = cond @ self.f_condT + self.f_cond_b            # [2, 512]
        cur = np.broadcast_to(noise, (2, noise.shape[-1])).astype(F32)
        tv = self.time_vec(steps)
        fd = c_emb.shape[-1]
        nb = len(self.f_blocks)
        for i in range(steps):
            y = c_emb + tv[i]
            mod = silu(y) @ self.f_ada_all + self.f_ada_all_b   # [2, 6*3*512 + 2*512]
            h = cur @ self.f_inT + self.f_in_b
            for j, b in enumerate(self.f_blocks):
                o = j * 3 * fd
                shift, sc, gate = mod[:, o:o + fd], mod[:, o + fd:o + 2 * fd], mod[:, o + 2 * fd:o + 3 * fd]
                hh = layer_norm(h, b["lnw"], b["lnb"], 1e-6) * (1 + sc) + shift
                hh = silu(hh @ b["m0"] + b["m0b"]) @ b["m2"] + b["m2b"]
                h = h + gate * hh
            o = nb * 3 * fd
            shift, sc = mod[:, o:o + fd], mod[:, o + fd:o + 2 * fd]
            h = layer_norm(h, None, None, 1e-6) * (1 + sc) + shift
            vel = h @ self.f_outT + self.f_out_b
            cur = cur + vel * F32(1.0 / steps)
        return cur

    # -- prefix -----------------------------------------------------------------------------------
    def prefix(self, ids, spk, ref):
        ids = np.asarray(ids, np.int64)
        t = self.text_embed[ids].astype(F32) @ self.text_upT                  # [T, d]
        tb = self.text_embed[np.full(len(ids), CFG["vocab_size"])].astype(F32) @ self.text_upT
        rows0 = [self.bos_text[None], t]
        rows1 = [self.bos_text[None], tb]
        spk = np.asarray(spk, F32)
        vrow = (spk @ self.spk_inT + self.spk_in_b)[None]
        head = spk @ self.head_voiceT
        rows0.append(vrow); rows1.append(vrow)
        if ref is not None and len(ref):
            r = (np.asarray(ref, F32)[:CFG["ref_frames"]] - self.emb_mean) / self.emb_std
            rr = r @ self.ref_inT + self.ref_tag
            rows0.append(rr); rows1.append(rr)
        return np.stack([np.concatenate(rows0, 0), np.concatenate(rows1, 0)], 0), head

    def generate(self, ids, spk, ref, max_frames, rng, guidance=1.25, temperature=0.3, steps=4, noises=None, cancel=None):
        """Yields raw-scale frames [32], one at a time."""
        pre, head = self.prefix(ids, spk, ref)
        P = pre.shape[1]
        n = P + 1 + max_frames + 1
        cache = self.new_cache(n)
        bos = (self.bos_frame @ self.frame_inT)
        x0 = np.concatenate([pre, np.broadcast_to(bos, (2, 1, self.d))], 1).astype(F32)
        seq = self.backbone(x0, 0, cache)
        z = seq[:, -1]
        eos = float(z[0] @ self.eos_w + self.eos_b)
        p = P + 1
        sq = F32(math.sqrt(temperature))
        g = F32(guidance)
        for t in range(max_frames):
            if eos > -1.0 or (cancel is not None and cancel()):
                return
            nz = (noises[t] if noises is not None else rng.standard_normal(CFG["latent_dim"]).astype(F32)) * sq
            xs = self.flow(z + head, nz, steps)
            x = xs[1] + g * (xs[0] - xs[1])
            yield x * self.emb_std + self.emb_mean
            nxt = np.broadcast_to(x @ self.frame_inT, (2, 1, self.d)).astype(F32)
            z = self.backbone(nxt, p, cache)[:, -1]
            eos = float(z[0] @ self.eos_w + self.eos_b)
            p += 1


# ---------------------------------------------------------------------------------------------------------------
class Codec:
    """Mimi-style decoder: 32-d latents at 12.5 Hz -> 24 kHz audio. Every layer is causal, so decoding a window that
    starts `ctx` frames early and dropping those samples gives exactly the same audio as a full-clip decode, once ctx
    covers the receptive field (the transformer's 2 x 250-step window = 32 latent frames)."""
    D = 512
    NH = 8
    CONTEXT = 250

    def __init__(self, W):
        g = lambda k: W[k].astype(F32)
        self.quantT = g("mimi.quantizer.output_proj.weight")[:, :, 0].T.copy()         # [32, 512]
        up = g("mimi.upsample.convtr.convtr.weight")[:, 0, :]                          # [512, 32]
        self.up_a, self.up_b = up[:, :16].T.copy(), up[:, 16:].T.copy()               # [16, 512] each
        self.tr = []
        for i in range(2):
            p = f"mimi.decoder_transformer.transformer.layers.{i}."
            self.tr.append(dict(n1w=g(p + "norm1.weight"), n1b=g(p + "norm1.bias"), n2w=g(p + "norm2.weight"), n2b=g(p + "norm2.bias"),
                                inT=g(p + "self_attn.in_proj.weight").T.copy(), oT=g(p + "self_attn.out_proj.weight").T.copy(),
                                ff1=g(p + "linear1.weight").T.copy(), ff2=g(p + "linear2.weight").T.copy(),
                                ls1=g(p + "layer_scale_1.scale"), ls2=g(p + "layer_scale_2.scale")))

        def conv_mm(name):  # torch (out, in, k) -> [k*in, out], shifted copies side by side (oldest first)
            w = g(name + ".weight")
            return w.transpose(2, 1, 0).reshape(-1, w.shape[0]).copy(), g(name + ".bias"), w.shape[2]

        def convtr_mm(name):  # torch (in, out, k=2s) -> [in, k*out] kernel-major
            w = g(name + ".weight")
            return w.transpose(0, 2, 1).reshape(w.shape[0], -1).copy(), g(name.replace(".weight", "") + ".bias")

        dp = "mimi.decoder.model."
        self.c0 = conv_mm(dp + "0.conv")
        self.stages = []
        idx = 1
        for r in (6, 5, 4):
            wt, bt = convtr_mm(dp + f"{idx + 1}.convtr")
            b = idx + 2
            self.stages.append((r, wt, bt, conv_mm(dp + f"{b}.block.1.conv"), conv_mm(dp + f"{b}.block.3.conv")))
            idx += 3
        self.cl = conv_mm(dp + "11.conv")
        hd = self.D // self.NH
        ds = np.arange(hd // 2, dtype=F32)
        freqs = np.exp(ds * (-math.log(10000.0) * 2 / hd))
        ang = np.arange(8192, dtype=F32)[:, None] * freqs[None]
        self.cos, self.sin = np.cos(ang).astype(F32), np.sin(ang).astype(F32)

    @staticmethod
    def _conv(x, wm, b, k):
        """x [T, C] causal conv with left zero padding."""
        if k == 1:
            return x @ wm + b
        T = x.shape[0]
        xp = np.concatenate([np.zeros((k - 1, x.shape[1]), F32), x], 0)
        cols = np.concatenate([xp[i:i + T] for i in range(k)], 1)
        return cols @ wm + b

    @staticmethod
    def _convtr(x, wm, b, s):
        T = x.shape[0]
        Y = (x @ wm).reshape(T, 2, s, -1)
        out = Y[:, 0].copy()
        out[1:] += Y[:-1, 1]
        return out.reshape(T * s, -1) + b

    def _transformer(self, x):
        T, C = x.shape
        H, hd = self.NH, C // self.NH
        cos, sin = self.cos[:T], self.sin[:T]
        qi = np.arange(T)[:, None]
        kj = np.arange(T)[None, :]
        mask = np.where((kj <= qi) & ((qi - kj) < self.CONTEXT), 0.0, -1e9).astype(F32)
        sc = F32(hd ** -0.5)
        for L in self.tr:
            h = layer_norm(x, L["n1w"], L["n1b"])
            qkv = (h @ L["inT"]).reshape(T, 3, H, hd)
            q = rope_interleaved(qkv[:, 0].transpose(1, 0, 2), cos, sin)
            k = rope_interleaved(qkv[:, 1].transpose(1, 0, 2), cos, sin)
            v = qkv[:, 2].transpose(1, 0, 2)
            s = (q @ k.transpose(0, 2, 1)) * sc + mask
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(-1, keepdims=True)
            y = (p @ v).transpose(1, 0, 2).reshape(T, C)
            x = x + L["ls1"] * (y @ L["oT"])
            h = layer_norm(x, L["n2w"], L["n2b"])
            x = x + L["ls2"] * (gelu_tanh(h @ L["ff1"]) @ L["ff2"])
        return x

    def decode(self, lat):
        """Full-clip decode: lat [T, 32] raw-scale frames -> [T*1920] float32 audio."""
        st = self.new_state()
        return self.decode_step(lat, st)

    # -- streaming ---------------------------------------------------------------------------------
    def new_state(self):
        """Carry-over between blocks: every op is causal, so this reproduces the full-clip result exactly."""
        st = {"prev_x": None, "kv": [None, None], "pos": 0, "c0": None, "stages": [[None, None, None] for _ in self.stages], "cl": None}
        return st

    @staticmethod
    def _conv_s(x, wm, b, k, hist):
        """Causal conv continuing from hist (the last k-1 input rows, or None at the start). Returns (y, new hist)."""
        if k == 1:
            return x @ wm + b, None
        if hist is None:
            hist = np.zeros((k - 1, x.shape[1]), F32)
        xp = np.concatenate([hist, x], 0)
        T = x.shape[0]
        cols = np.concatenate([xp[i:i + T] for i in range(k)], 1)
        return cols @ wm + b, xp[-(k - 1):].copy()

    @staticmethod
    def _convtr_s(x, wm, b, s, carry):
        T = x.shape[0]
        Y = (x @ wm).reshape(T, 2, s, -1)
        out = Y[:, 0].copy()
        if carry is not None:
            out[0] += carry
        out[1:] += Y[:-1, 1]
        return out.reshape(T * s, -1) + b, Y[-1, 1].copy()

    def _transformer_s(self, x, st):
        T, C = x.shape
        H, hd = self.NH, C // self.NH
        p0 = st["pos"]
        cos, sin = self.cos[p0:p0 + T], self.sin[p0:p0 + T]
        sc = F32(hd ** -0.5)
        W = self.CONTEXT
        for li, L in enumerate(self.tr):
            h = layer_norm(x, L["n1w"], L["n1b"])
            qkv = (h @ L["inT"]).reshape(T, 3, H, hd)
            q = rope_interleaved(qkv[:, 0].transpose(1, 0, 2), cos, sin)
            k = rope_interleaved(qkv[:, 1].transpose(1, 0, 2), cos, sin)
            v = qkv[:, 2].transpose(1, 0, 2)
            old = st["kv"][li]
            if old is not None:
                k_all = np.concatenate([old[0], k], 1)
                v_all = np.concatenate([old[1], v], 1)
            else:
                k_all, v_all = k, v
            K = k_all.shape[1]
            off = K - T                                   # keys before the first new query
            qi = np.arange(T)[:, None] + off
            kj = np.arange(K)[None, :]
            mask = np.where((kj <= qi) & ((qi - kj) < W), 0.0, -1e9).astype(F32)
            s = (q @ k_all.transpose(0, 2, 1)) * sc + mask
            s = s - s.max(-1, keepdims=True)
            pr = np.exp(s)
            pr /= pr.sum(-1, keepdims=True)
            y = (pr @ v_all).transpose(1, 0, 2).reshape(T, C)
            keep = W - 1
            st["kv"][li] = (k_all[:, -keep:].copy(), v_all[:, -keep:].copy())
            x = x + L["ls1"] * (y @ L["oT"])
            h = layer_norm(x, L["n2w"], L["n2b"])
            x = x + L["ls2"] * (gelu_tanh(h @ L["ff1"]) @ L["ff2"])
        st["pos"] = p0 + T
        return x

    def decode_step(self, lat, st):
        """Decode the next block of frames [T, 32] given the stream state; returns [T*1920] audio."""
        lat = np.asarray(lat, F32)
        T = lat.shape[0]
        x = lat @ self.quantT
        up = np.empty((T, 16, self.D), F32)
        up[:] = x[:, None, :] * self.up_a[None]
        if T > 1:
            up[1:] += x[:-1, None, :] * self.up_b[None]
        if st["prev_x"] is not None:
            up[0] += st["prev_x"][None, :] * self.up_b
        st["prev_x"] = x[-1].copy()
        if st["pos"] + T * 16 > self.cos.shape[0] - 16:        # rotary positions only matter relatively: rebase
            self._rebase(st)
        x = self._transformer_s(up.reshape(T * 16, self.D), st)
        x, st["c0"] = self._conv_s(x, *self.c0, st["c0"])
        for i, (r, wt, bt, c1, c2) in enumerate(self.stages):
            ss = st["stages"][i]
            x, ss[0] = self._convtr_s(elu(x), wt, bt, r, ss[0])
            h, ss[1] = self._conv_s(elu(x), *c1, ss[1])
            h2, ss[2] = self._conv_s(elu(h), *c2, ss[2])
            x = x + h2
        x, st["cl"] = self._conv_s(elu(x), *self.cl, st["cl"])
        return x[:, 0]

    def _rebase(self, st):
        """Keep rotary positions small on very long streams: the cached keys are re-rotated to start at 0."""
        kept = 0
        for li in range(2):
            if st["kv"][li] is None:
                continue
            k, v = st["kv"][li]
            n = k.shape[1]
            kept = n
            shift = st["pos"] - n
            # undo rotation by -shift: rotate with angle (p - shift) = rotate by -shift
            c, s_ = self.cos[shift:shift + 1], self.sin[shift:shift + 1]
            k2 = np.empty_like(k)
            k2[..., 0::2] = k[..., 0::2] * c + k[..., 1::2] * s_
            k2[..., 1::2] = -k[..., 0::2] * s_ + k[..., 1::2] * c
            st["kv"][li] = (k2, v)
        st["pos"] = kept


# ---------------------------------------------------------------------------------------------------------------
class HimaEngine:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.model = SpeechModel(load_safetensors(os.path.join(data_dir, "speech.safetensors")))
        self.codec = Codec(load_safetensors(os.path.join(data_dir, "codec.safetensors")))
        vw = load_safetensors(os.path.join(data_dir, "voices.safetensors"))
        meta = json.load(open(os.path.join(data_dir, "voices.json"), encoding="utf-8"))
        self.voices = [(v["name"], v["gender"]) for v in meta["voices"]]
        self._vec = {n: vw["vec_" + n].astype(F32) for n, _ in self.voices}
        self._ref = {n: vw["ref_" + n].astype(F32) for n, _ in self.voices}
        self.rng = np.random.default_rng()

    @staticmethod
    def frame_limit(norm_text):
        letters = sum(ch.isalnum() or 0x0900 <= ord(ch) <= 0x0D7F for ch in norm_text)
        return int(np.ceil((2.0 * 0.092 * letters + 1.0) * 12.5))

    def stream(self, ids, voice, max_frames=375, blocks=(3, 5, 8), cancel=None, noises=None, seed=None):
        """Generate speech for one sentence and yield audio blocks as soon as they are ready.
        Blocks grow (3, 5, then 8 frames; 80 ms each) so the first sound comes quickly and later blocks keep ahead."""
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        st = self.codec.new_state()
        pending = []
        bi = 0
        gen = self.model.generate(ids, self._vec[voice], self._ref[voice], max_frames, rng,
                                  SAMPLER["guidance"], SAMPLER["temperature"], SAMPLER["flow_steps"], noises, cancel)
        for f in gen:
            pending.append(f)
            if len(pending) >= blocks[min(bi, len(blocks) - 1)]:
                yield self.codec.decode_step(np.stack(pending), st)
                pending = []
                bi += 1
        if cancel is not None and cancel():
            return
        if pending:
            yield self.codec.decode_step(np.stack(pending), st)
