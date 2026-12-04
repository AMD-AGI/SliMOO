# Modifications Copyright © 2025 Advanced Micro Devices, Inc. All rights reserved.
#
import os
from types import MethodType


def read_keep(spec):
    if not spec:
        return []
    text = open(spec).read() if os.path.isfile(spec) else spec
    ids = []
    for tok in text.replace(",", " ").split():
        if tok.startswith("#"):
            continue
        try:
            ids.append(int(tok))
        except ValueError:
            raise SystemExit(f"bad keep-layer id: {tok}")
    return ids


def edge_keep(n, edge):
    if edge <= 0:
        return set()
    if edge * 2 >= n:
        raise SystemExit(f"keep_edge={edge} leaves nothing to prune in {n} layers")
    return set(range(edge)) | set(range(n - edge, n))


def to_list(state, block):
    if block:
        return list(state["attn"])
    return list(state["attn"]) + list(state["mlp"])


def from_list(lst, n, block):
    if block:
        row = list(lst)
        return {"attn": row, "mlp": list(row)}
    return {"attn": list(lst[:n]), "mlp": list(lst[n:])}


def mask_key(state):
    return (tuple(state["attn"]), tuple(state["mlp"]))


def respects_keep(state, keep):
    for i in keep:
        if state["attn"][i] or state["mlp"][i]:
            return False
    return True


def legal_positions(n, keep, block):
    layers = [i for i in range(n) if i not in keep]
    if block:
        return layers
    return layers + [i + n for i in layers]


def config_line(state, block):
    n = len(state["attn"])
    if block:
        return str([i for i in range(n) if state["attn"][i]])
    tags = []
    for i in range(n):
        a, m = state["attn"][i], state["mlp"][i]
        if a and m:
            tags.append("attn+mlp")
        elif a:
            tags.append("attn")
        elif m:
            tags.append("mlp")
        else:
            tags.append("none")
    return str(tags)


def bind(module):
    if not hasattr(module, "_orig_forward"):
        module._orig_forward = module.forward


def _drop_attn(module):
    def fwd(self, hidden_states, *args, **kwargs):
        return 0, None
    module.forward = MethodType(fwd, module)


def _drop_mlp(module):
    def fwd(self, hidden_states, *args, **kwargs):
        return 0
    module.forward = MethodType(fwd, module)


def _restore(module):
    module.forward = module._orig_forward


def apply_mask(layers, state):
    for i, layer in enumerate(layers):
        if state["attn"][i]:
            _drop_attn(layer.self_attn)
        else:
            _restore(layer.self_attn)
        if state["mlp"][i]:
            _drop_mlp(layer.mlp)
        else:
            _restore(layer.mlp)
