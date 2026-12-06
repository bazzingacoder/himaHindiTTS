"""Streaming codec decoder as one ONNX graph: decodes a block of latent frames given the carried-over state.

Inputs : lat[T,32], prev_x[1,512], k0/v0/k1/v1[8,Lc,64], cos/sin[N,32] (N=16T), mask[N,Lc+N],
         s_c0[1,512,6], s_tr{i}[1,Cout,stride], s_r{i}[1,C,2] (i=0..2), s_cl[1,64,2]
Outputs: audio[T*1920], prev_x_o, k0o/v0o/k1o/v1o[8,Lc+N,64], and the new conv states (same names + '_o').
"""
import os
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_graphs import G, F  # noqa: E402


def build_codec(W):
    g = G()
    w = lambda k: W[k].astype(np.float32)
    D, H, hd = 512, 8, 64
    quantT = w("mimi.quantizer.output_proj.weight")[:, :, 0].T
    up = w("mimi.upsample.convtr.convtr.weight")[:, 0, :]
    up_a, up_b = up[:, :16].T, up[:, 16:].T                       # [16,512]
    x = g.mm("lat", quantT)                                         # [T,512]
    a = g.mul(g.op("Unsqueeze", [x, g.c([1])]), g.w(up_a, "upa"))   # [T,16,512]
    T_1 = g.op("Sub", [g.slice(g.op("Shape", ["lat"]), 0, 1, 0), g.c([1])])
    xprev = g.op("Concat", ["prev_x", g.op("Slice", [x, g.c([0]), T_1, g.c([0])])], axis=0)
    b = g.mul(g.op("Unsqueeze", [xprev, g.c([1])]), g.w(up_b, "upb"))
    g.nodes.append(helper.make_node("Slice", [x, g.c([-1]), g.c([2 ** 62]), g.c([0])], ["prev_x_o"]))
    h = g.reshape(g.add(a, b), [-1, D])                             # [N,512]
    cos = g.op("Unsqueeze", ["cos", g.c([0])])                      # [1,N,32]
    sin = g.op("Unsqueeze", ["sin", g.c([0])])
    sc = g.c([hd ** -0.5], np.float32)
    for li in range(2):
        p = f"mimi.decoder_transformer.transformer.layers.{li}."
        y = g.ln(h, w(p + "norm1.weight"), w(p + "norm1.bias"))
        qkv = g.reshape(g.mm(y, w(p + "self_attn.in_proj.weight").T), [-1, 3, H, hd])
        q = g.op("Transpose", [g.op("Squeeze", [g.slice(qkv, 0, 1, 1), g.c([1])])], perm=[1, 0, 2])   # [H,N,hd]
        k = g.op("Transpose", [g.op("Squeeze", [g.slice(qkv, 1, 2, 1), g.c([1])])], perm=[1, 0, 2])
        v = g.op("Transpose", [g.op("Squeeze", [g.slice(qkv, 2, 3, 1), g.c([1])])], perm=[1, 0, 2])
        q, k = g.rope(q, cos, sin), g.rope(k, cos, sin)
        K = f"k{li}o"
        V = f"v{li}o"
        g.nodes.append(helper.make_node("Concat", [f"k{li}", k], [K], axis=1))
        g.nodes.append(helper.make_node("Concat", [f"v{li}", v], [V], axis=1))
        s = g.add(g.mul(g.op("MatMul", [q, g.op("Transpose", [K], perm=[0, 2, 1])]), sc), "mask")
        att = g.op("MatMul", [g.op("Softmax", [s], axis=-1), V])                  # [H,N,hd]
        att = g.reshape(g.op("Transpose", [att], perm=[1, 0, 2]), [-1, D])
        h = g.add(h, g.mul(g.mm(att, w(p + "self_attn.out_proj.weight").T), g.w(w(p + "layer_scale_1.scale"), "ls")))
        y = g.ln(h, w(p + "norm2.weight"), w(p + "norm2.bias"))
        h = g.add(h, g.mul(g.mm(g.gelu_tanh(g.mm(y, w(p + "linear1.weight").T)), w(p + "linear2.weight").T),
                           g.w(w(p + "layer_scale_2.scale"), "ls")))
    xc = g.op("Unsqueeze", [g.op("Transpose", [h], perm=[1, 0]), g.c([0])])         # [1,512,N]

    def elu(t):
        return g.op("Elu", [t], alpha=1.0)

    def conv(t, name, state_in, state_out):
        wt = w(name + ".weight")
        k = wt.shape[2]
        if k == 1:
            return g.op("Conv", [t, g.w(wt, "cw"), g.w(w(name + ".bias"), "cb")])
        full = g.op("Concat", [state_in, t], axis=2)
        g.nodes.append(helper.make_node("Slice", [full, g.c([-(k - 1)]), g.c([2 ** 62]), g.c([2])], [state_out]))
        return g.op("Conv", [full, g.w(wt, "cw"), g.w(w(name + ".bias"), "cb")])

    def convtr(t, name, stride, state_in, state_out):
        wt = w(name + ".weight")                                     # [in, out, 2*stride]
        y = g.op("ConvTranspose", [t, g.w(wt, "tw")], strides=[stride])   # [1,out,(n+1)*stride]
        n_s = g.op("Mul", [g.slice(g.op("Shape", [t]), 2, 3, 0), g.c([stride])])
        main = g.op("Slice", [y, g.c([0]), n_s, g.c([2])])
        g.nodes.append(helper.make_node("Slice", [y, n_s, g.c([2 ** 62]), g.c([2])], [state_out]))
        pad_r = g.op("Sub", [n_s, g.c([stride])])
        pads = g.op("Concat", [g.c([0, 0, 0, 0, 0]), pad_r], axis=0)
        carry = g.op("Pad", [state_in, pads])
        return g.add(g.add(main, carry), g.w(w(name + ".bias")[None, :, None], "tb"))

    dp = "mimi.decoder.model."
    xc = conv(xc, dp + "0.conv", "s_c0", "s_c0_o")
    for i, (r, idx) in enumerate(((6, 1), (5, 4), (4, 7))):
        xc = convtr(elu(xc), dp + f"{idx + 1}.convtr", r, f"s_tr{i}", f"s_tr{i}_o")
        hh = conv(elu(xc), dp + f"{idx + 2}.block.1.conv", f"s_r{i}", f"s_r{i}_o")
        xc = g.add(xc, conv(elu(hh), dp + f"{idx + 2}.block.3.conv", None, None))
    xc = conv(elu(xc), dp + "11.conv", "s_cl", "s_cl_o")
    g.nodes.append(helper.make_node("Reshape", [xc, g.c([-1])], ["audio"]))

    vi = helper.make_tensor_value_info
    chans = [(256, 6, 256), (128, 5, 128), (64, 4, 64)]   # (convtr out, stride, residual conv in)
    ins = [vi("lat", F, ["T", 32]), vi("prev_x", F, [1, D])]
    outs = [vi("audio", F, ["S"]), vi("prev_x_o", F, [1, D])]
    for li in range(2):
        for kv in "kv":
            ins.append(vi(f"{kv}{li}", F, [H, "Lc", hd]))
            outs.append(vi(f"{kv}{li}o", F, [H, "Lo", hd]))
    ins += [vi("cos", F, ["N", 32]), vi("sin", F, ["N", 32]), vi("mask", F, ["N", "M"]), vi("s_c0", F, [1, D, 6])]
    outs.append(vi("s_c0_o", F, [1, D, 6]))
    for i, (co, s, ci) in enumerate(chans):
        ins += [vi(f"s_tr{i}", F, [1, co, s]), vi(f"s_r{i}", F, [1, ci, 2])]
        outs += [vi(f"s_tr{i}_o", F, [1, co, s]), vi(f"s_r{i}_o", F, [1, ci, 2])]
    ins.append(vi("s_cl", F, [1, 64, 2]))
    outs.append(vi("s_cl_o", F, [1, 64, 2]))
    return g.model(ins, outs, "hima_codec")
