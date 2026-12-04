# Modifications Copyright © 2025 Advanced Micro Devices, Inc. All rights reserved.
#
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange

from src.mask import apply_mask


@torch.no_grad()
def sparse_kl(model, sequences, teacher, masks=None):
    device = next(model.parameters()).device
    kl_run, ent_run, seen = 0.0, 0.0, 0
    for i, seq in enumerate(sequences):
        torch.cuda.empty_cache()
        values, index = teacher[i]
        full = model(seq.to(device), use_cache=False).logits
        index = index.to(device=full.device, dtype=torch.long)
        values = values.to(device=full.device)
        pred = full.gather(-1, index)[:, :-1, :]
        del full
        target = values[:, :-1, :]
        if pred.shape[1] == 0:
            continue
        if masks is not None:
            m = masks[i].to(device=pred.device)[:, :-1].bool().reshape(-1)
            if not m.any():
                continue
            pred = pred.reshape(-1, pred.size(-1))[m]
            target = target.reshape(-1, target.size(-1))[m]
        else:
            pred = pred.reshape(-1, pred.size(-1))
            target = target.reshape(-1, target.size(-1))
        logp = pred.log_softmax(-1)
        logq = target.log_softmax(-1)
        loss = F.kl_div(logp, logq, log_target=True, reduction="batchmean")
        ent = -(logq.exp() * logq).sum(-1).mean()
        elems = pred.numel()
        a = elems / (seen + elems)
        b = seen / (seen + elems)
        kl_run = a * loss + b * kl_run
        ent_run = a * ent + b * ent_run
        seen += elems
    if seen == 0:
        return 0.0, 0.0
    return float(kl_run), float(ent_run)


def fitness(model, sequences, teacher, masks):
    kl, ent = sparse_kl(model, sequences, teacher, masks)
    rho = kl / (ent + 1e-6)
    if math.isnan(rho):
        rho = 1.0
    return rho / (1.0 + rho)


def _take(seq, values, index, masks, mid, take):
    out_m = None if masks is None else masks[mid][:, :take]
    return seq[:, :take], (values[:, :take], index[:, :take]), out_m


def sample_batch(proto, teacher, num_tokens):
    batch = {}
    for name, meta in proto.items():
        n_seq = len(meta["data"])
        if n_seq == 0:
            raise RuntimeError(f"no sequences for {name}")
        xs, ys, ms, used = [], [], [], []
        tok = 0
        while tok < num_tokens:
            if len(used) >= n_seq:
                break
            mid = random.randint(0, n_seq - 1)
            if mid in used:
                continue
            used.append(mid)
            take = min(meta["data"][mid].shape[1], num_tokens - tok)
            x, y, m = _take(meta["data"][mid], *teacher[name][mid], meta["masks"], mid, take)
            xs.append(x)
            ys.append(y)
            if m is not None:
                ms.append(m)
            tok += take
        batch[name] = {"x": xs, "y": ys, "m": ms or None}
    return batch


def profile_batch(proto, teacher, num_tokens, seed):
    rng = random.Random(seed)
    batch = {}
    for name, meta in proto.items():
        n_seq = len(meta["data"])
        if n_seq == 0:
            raise RuntimeError(f"no sequences for {name}")
        order = list(range(n_seq))
        rng.shuffle(order)
        xs, ys, ms = [], [], []
        tok = 0
        for mid in order:
            if tok >= num_tokens:
                break
            take = min(meta["data"][mid].shape[1], num_tokens - tok)
            x, y, m = _take(meta["data"][mid], *teacher[name][mid], meta["masks"], mid, take)
            xs.append(x)
            ys.append(y)
            if m is not None:
                ms.append(m)
            tok += take
        batch[name] = {"x": xs, "y": ys, "m": ms or None}
    return batch


def _dense(n):
    return {"attn": [False] * n, "mlp": [False] * n}


@torch.no_grad()
def teacher_logits(model, proto, topk):
    device = next(model.parameters()).device
    teacher = {}
    total = 0
    for name, meta in proto.items():
        teacher[name] = []
        for seq in tqdm(meta["data"], desc=f"logits {name}", leave=False):
            logits = model(seq.to(device), use_cache=False).logits.cpu()
            values, index = logits.topk(k=topk, dim=-1)
            index = index.to(torch.int32)
            teacher[name].append((values, index))
            total += values.numel() * values.element_size()
            total += index.numel() * index.element_size()
            del logits
    print(f"teacher logits {total / (1024 ** 3):.2f} GB")
    return teacher


@torch.no_grad()
def profile(model, layers, proto, teacher, num_tokens, keep, block):
    n = len(layers)
    names = list(proto)
    batch = profile_batch(proto, teacher, num_tokens, 42)
    apply_mask(layers, _dense(n))
    base = []
    for name in names:
        b = batch[name]
        base.append(fitness(model, b["x"], b["y"], b["m"]))
    print("dense", "  ".join(f"{k} {v:.4f}" for k, v in zip(names, base)))

    t = len(names)
    if block:
        imp = np.zeros((t, n))
        for i in trange(n, desc="tlip"):
            if i in keep:
                continue
            state = _dense(n)
            state["attn"][i] = state["mlp"][i] = True
            apply_mask(layers, state)
            for r, name in enumerate(names):
                b = batch[name]
                imp[r, i] = fitness(model, b["x"], b["y"], b["m"]) - base[r]
        apply_mask(layers, _dense(n))
        return imp, names

    attn = np.zeros((t, n))
    mlp = np.zeros((t, n))
    for kind, dest in (("attn", attn), ("mlp", mlp)):
        for i in trange(n, desc=f"tlip {kind}"):
            if i in keep:
                continue
            state = _dense(n)
            state[kind][i] = True
            apply_mask(layers, state)
            for r, name in enumerate(names):
                b = batch[name]
                dest[r, i] = fitness(model, b["x"], b["y"], b["m"]) - base[r]
    apply_mask(layers, _dense(n))
    return np.concatenate([attn, mlp], axis=1), names


def print_importance(imp, names, n, block, keep):
    for r, name in enumerate(names):
        shown = []
        for j in np.argsort(-imp[r]):
            if len(shown) == 5:
                break
            j = int(j)
            layer = j if j < n else j - n
            if layer in keep:
                continue
            label = str(j) if block else (f"a{j}" if j < n else f"m{j - n}")
            shown.append(f"{label}:{imp[r, j]:.4f}")
        print(f"  {name:12s} " + "  ".join(shown))
