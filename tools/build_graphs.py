"""Build ONNX graphs for the Hima speech model (backbone with KV cache, and the flow-matching head) straight from the
safetensors weights, using onnx.helper (no PyTorch needed).

backbone.onnx  x[2,T,576], past_k/past_v[L,12,2,9,64], cos/sin[T,32], mask[T,L+T]
               -> h_last[2,576] (output-normed last position), new_k/new_v[T,12,2,9,64]
flow.onnx      z[2,576], head[576], noise[1,32] -> x[1,32] (guided latent, normalised), next_in[1,576]
"""
import os
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hima_numpy as E  # noqa: E402

F = TensorProto.FLOAT
I64 = TensorProto.INT64
OPSET = 17


class G:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0
        self._consts = {}

    def name(self, p="t"):
        self.n += 1
        return f"{p}_{self.n}"

    def w(self, arr, p="w"):
        nm = self.name(p)
        self.inits.append(numpy_helper.from_array(np.require(arr, requirements="C"), nm))
        return nm

    def c(self, vals, dtype=np.int64):
        key = (tuple(np.array(vals).ravel().tolist()), np.dtype(dtype).str, np.array(vals).shape)
        if key not in self._consts:
            self._consts[key] = self.w(np.array(vals, dtype=dtype), "c")
        return self._consts[key]

    def op(self, typ, ins, n_out=1, **attrs):
        outs = [self.name(typ.lower()) for _ in range(n_out)]
        self.nodes.append(helper.make_node(typ, list(ins), outs, **attrs))
        return outs[0] if n_out == 1 else outs

    # helpers
    def mm(self, x, wT):
        return self.op("MatMul", [x, self.w(wT.astype(np.float32), "W")])

    def add(self, a, b):
        return self.op("Add", [a, b])

    def mul(self, a, b):
        return self.op("Mul", [a, b])

    def ln(self, x, w=None, b=None, eps=1e-5, dim=None):
        dim = dim or (w.shape[0] if w is not None else None)
        w = self.w((w if w is not None else np.ones(dim)).astype(np.float32), "lnw")
        b = self.w((b if b is not None else np.zeros(dim)).astype(np.float32), "lnb")
        return self.op("LayerNormalization", [x, w, b], axis=-1, epsilon=eps)

    def silu(self, x):
        return self.mul(x, self.op("Sigmoid", [x]))

    def gelu_tanh(self, x):
        c = float(np.sqrt(2 / np.pi))
        x3 = self.mul(self.mul(x, x), x)
        inner = self.mul(self.add(x, self.mul(x3, self.c([0.044715], np.float32))), self.c([c], np.float32))
        t = self.op("Tanh", [inner])
        return self.mul(self.mul(x, self.c([0.5], np.float32)), self.add(t, self.c([1.0], np.float32)))

    def rms(self, x, w, eps=1e-6):
        ms = self.op("ReduceMean", [self.mul(x, x)], axes=[-1], keepdims=1)
        inv = self.op("Reciprocal", [self.op("Sqrt", [self.add(ms, self.c([eps], np.float32))])])
        return self.mul(self.mul(x, inv), self.w(w.astype(np.float32), "rmsw"))

    def slice(self, x, start, end, axis):
        return self.op("Slice", [x, self.c([start]), self.c([end]), self.c([axis])])

    def reshape(self, x, shape):
        return self.op("Reshape", [x, self.c(shape)])

    def rope(self, x, cos, sin):
        """x [..., 64] interleaved pairs; cos/sin broadcastable to [..., 32]."""
        shp = self.op("Shape", [x])
        lead = self.slice(shp, 0, -1, 0)
        pairs = self.op("Concat", [lead, self.c([32, 2])], axis=0)
        xp = self.op("Reshape", [x, pairs])
        x1 = self.op("Squeeze", [self.slice(xp, 0, 1, -1), self.c([-1])])
        x2 = self.op("Squeeze", [self.slice(xp, 1, 2, -1), self.c([-1])])
        o1 = self.op("Sub", [self.mul(x1, cos), self.mul(x2, sin)])
        o2 = self.add(self.mul(x1, sin), self.mul(x2, cos))
        st = self.op("Concat", [self.op("Unsqueeze", [o1, self.c([-1])]), self.op("Unsqueeze", [o2, self.c([-1])])], axis=-1)
        return self.op("Reshape", [st, shp])

    def model(self, inputs, outputs, name):
        g = helper.make_graph(self.nodes, name, inputs, outputs, self.inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="hima-nvda")
        m.ir_version = 8
        return m


def build_backbone(m: E.SpeechModel):
    g = G()
    H, hd, d = m.H, m.hd, m.d
    x = "x"
    cos = g.op("Unsqueeze", ["cos", g.c([0, 2])])      # [1,T,1,32]
    sin = g.op("Unsqueeze", ["sin", g.c([0, 2])])
    scale = g.c([hd ** -0.5], np.float32)
    shp_bt = g.slice(g.op("Shape", ["x"]), 0, 2, 0)      # [2, T]
    shp_qkv = g.op("Concat", [shp_bt, g.c([3, H, hd])], axis=0)
    shp_out = g.op("Concat", [shp_bt, g.c([d])], axis=0)
    new_k, new_v = [], []
    for i, L in enumerate(m.layers):
        h = g.ln(x, L["n1w"], L["n1b"])
        qkv = g.op("Reshape", [g.mm(h, L["qkv"]), shp_qkv])                    # [2,T,3,H,hd]
        q = g.op("Squeeze", [g.slice(qkv, 0, 1, 2), g.c([2])])                # [2,T,H,hd]
        k = g.op("Squeeze", [g.slice(qkv, 1, 2, 2), g.c([2])])
        v = g.op("Squeeze", [g.slice(qkv, 2, 3, 2), g.c([2])])
        q = g.rope(g.rms(q, L["qn"]), cos, sin)
        k = g.rope(g.rms(k, L["kn"]), cos, sin)
        kt = g.op("Transpose", [k], perm=[1, 0, 2, 3])                         # [T,2,H,hd]
        vt = g.op("Transpose", [v], perm=[1, 0, 2, 3])
        new_k.append(g.op("Unsqueeze", [kt, g.c([1])]))
        new_v.append(g.op("Unsqueeze", [vt, g.c([1])]))
        pk = g.op("Gather", ["past_k", g.c(i)], axis=1)                          # [L,2,H,hd]
        pv = g.op("Gather", ["past_v", g.c(i)], axis=1)
        K = g.op("Concat", [pk, kt], axis=0)                                     # [L+T,2,H,hd]
        V = g.op("Concat", [pv, vt], axis=0)
        Kp = g.op("Transpose", [K], perm=[1, 2, 3, 0])                           # [2,H,hd,L+T]
        Vp = g.op("Transpose", [V], perm=[1, 2, 0, 3])                           # [2,H,L+T,hd]
        qp = g.op("Transpose", [q], perm=[0, 2, 1, 3])                           # [2,H,T,hd]
        s = g.add(g.mul(g.op("MatMul", [qp, Kp]), scale), "mask")
        p = g.op("Softmax", [s], axis=-1)
        y = g.op("Transpose", [g.op("MatMul", [p, Vp])], perm=[0, 2, 1, 3])     # [2,T,H,hd]
        y = g.op("Reshape", [y, shp_out])
        x = g.add(x, g.mul(g.mm(y, L["oT"]), g.w(L["ls1"], "ls")))
        h2 = g.ln(x, L["n2w"], L["n2b"])
        x = g.add(x, g.mul(g.mm(g.gelu_tanh(g.mm(h2, L["ff1"])), L["ff2"]), g.w(L["ls2"], "ls")))
    last = g.op("Squeeze", [g.slice(x, -1, 2 ** 62, 1), g.c([1])])               # [2,d]
    g.nodes.append(helper.make_node("LayerNormalization", [last, g.w(m.on_w, "lnw"), g.w(m.on_b, "lnb")], ["h_last"],
                                    axis=-1, epsilon=1e-5))
    g.nodes.append(helper.make_node("Concat", new_k, ["new_k"], axis=1))
    g.nodes.append(helper.make_node("Concat", new_v, ["new_v"], axis=1))
    vi = helper.make_tensor_value_info
    ins = [vi("x", F, [2, "T", d]), vi("past_k", F, ["L", 12, 2, H, hd]), vi("past_v", F, ["L", 12, 2, H, hd]),
           vi("cos", F, ["T", hd // 2]), vi("sin", F, ["T", hd // 2]), vi("mask", F, ["T", "LT"])]
    outs = [vi("h_last", F, [2, d]), vi("new_k", F, ["T", 12, 2, H, hd]), vi("new_v", F, ["T", 12, 2, H, hd])]
    return g.model(ins, outs, "hima_backbone")


def build_flow(m: E.SpeechModel, steps=4, guidance=1.25):
    g = G()
    fd = 512
    nb = len(m.f_blocks)
    cond = g.add("z", "head")
    c_emb = g.add(g.mm(cond, m.f_condT), g.w(m.f_cond_b, "b"))                    # [2,512]
    tv = np.stack(m.time_vec(steps))[:, None, :]                                    # [steps,1,512]
    Y = g.silu(g.add(g.op("Unsqueeze", [c_emb, g.c([0])]), g.w(tv.astype(np.float32), "tv")))  # [steps,2,512]
    MOD = g.add(g.mm(Y, m.f_ada_all), g.w(m.f_ada_all_b, "b"))                    # [steps,2,N]: one weight read
    cur = g.op("Expand", ["noise", g.c([2, 32])])
    for i in range(steps):
        mod = g.op("Squeeze", [g.slice(MOD, i, i + 1, 0), g.c([0])])              # [2,N]
        h = g.add(g.mm(cur, m.f_inT), g.w(m.f_in_b, "b"))
        for j, b in enumerate(m.f_blocks):
            o = j * 3 * fd
            shift, sc, gate = g.slice(mod, o, o + fd, 1), g.slice(mod, o + fd, o + 2 * fd, 1), g.slice(mod, o + 2 * fd, o + 3 * fd, 1)
            hh = g.add(g.mul(g.ln(h, b["lnw"], b["lnb"], 1e-6), g.add(sc, g.c([1.0], np.float32))), shift)
            hh = g.add(g.mm(g.silu(g.add(g.mm(hh, b["m0"]), g.w(b["m0b"], "b"))), b["m2"]), g.w(b["m2b"], "b"))
            h = g.add(h, g.mul(gate, hh))
        o = nb * 3 * fd
        shift, sc = g.slice(mod, o, o + fd, 1), g.slice(mod, o + fd, o + 2 * fd, 1)
        h = g.add(g.mul(g.ln(h, None, None, 1e-6, dim=fd), g.add(sc, g.c([1.0], np.float32))), shift)
        vel = g.add(g.mm(h, m.f_outT), g.w(m.f_out_b, "b"))
        cur = g.add(cur, g.mul(vel, g.c([1.0 / steps], np.float32)))
    c0 = g.slice(cur, 0, 1, 0)
    c1 = g.slice(cur, 1, 2, 0)
    g.nodes.append(helper.make_node("Add", [c1, g.mul(g.op("Sub", [c0, c1]), g.c([guidance], np.float32))], ["xg"]))
    g.nodes.append(helper.make_node("MatMul", ["xg", g.w(m.frame_inT, "W")], ["next_in"]))
    vi = helper.make_tensor_value_info
    ins = [vi("z", F, [2, 576]), vi("head", F, [576]), vi("noise", F, [1, 32])]
    outs = [vi("xg", F, [1, 32]), vi("next_in", F, [1, 576])]
    return g.model(ins, outs, "hima_flow")
