# Modifications Copyright © 2025 Advanced Micro Devices, Inc. All rights reserved.
#
import copy
import random

import numpy as np
from pymoo.indicators.hv import Hypervolume as HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from tqdm import tqdm

from src.mask import apply_mask, from_list, legal_positions, to_list
from src.objectives import fitness, sample_batch


def softmax(logits):
    x = np.asarray(logits, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    return e / (e.sum() + 1e-10)


def ref_point(F):
    return np.maximum(F.max(axis=0) + 1e-6, 1.1)


def crowding(F):
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n)
    for j in range(m):
        order = np.argsort(F[:, j])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span < 1e-12:
            continue
        for i in range(1, n - 1):
            dist[order[i]] += (F[order[i + 1], j] - F[order[i - 1], j]) / span
    return dist


def _hv_pick(front_F, k, ref):
    hv = HV(ref_point=ref)
    avail = list(range(len(front_F)))
    chosen = []
    for _ in range(min(k, len(avail))):
        best_v, best_i = -np.inf, avail[0]
        for i in avail:
            v = float(hv(front_F[chosen + [i]]))
            if v > best_v:
                best_v, best_i = v, i
        chosen.append(best_i)
        avail.remove(best_i)
    return chosen


def nsga_select(fitnesses, num_survive):
    F = np.asarray(fitnesses, dtype=float)
    n = len(F)
    if n <= num_survive:
        return list(range(n))
    fronts = NonDominatedSorting().do(F)
    ref = ref_point(F)
    selected = []
    for front in fronts:
        front = front.tolist()
        if len(selected) + len(front) <= num_survive:
            selected.extend(front)
            continue
        remaining = num_survive - len(selected)
        if remaining <= 0:
            break
        front_F = F[front]
        if len(front) <= 30:
            picked = _hv_pick(front_F, remaining, ref)
        else:
            picked = np.argsort(-crowding(front_F))[:remaining].tolist()
        selected.extend(front[c] for c in picked)
        break
    return selected


class Archive:
    def __init__(self, limit):
        self.limit = limit
        self.states = []
        self.fits = []

    def add(self, states, fits):
        states = self.states + list(states)
        fits = self.fits + list(fits)
        if not fits:
            return
        F = np.asarray(fits, dtype=float)
        nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        self.states = [states[i] for i in nd]
        self.fits = [fits[i] for i in nd]
        if len(self.states) > self.limit:
            order = np.argsort(-crowding(np.asarray(self.fits, dtype=float)))[: self.limit]
            self.states = [self.states[i] for i in order]
            self.fits = [self.fits[i] for i in order]

    def parents(self, k):
        if not self.states:
            return []
        k = min(k, len(self.states))
        pick = random.sample(range(len(self.states)), k)
        return [copy.deepcopy(self.states[i]) for i in pick]

    def hypervolume(self):
        if not self.fits:
            return 0.0
        F = np.asarray(self.fits, dtype=float)
        return float(HV(ref_point=ref_point(F))(F))


class Temperature:
    def __init__(self, t0, lo=0.1, hi=5.0, patience=3, decay=0.9, growth=1.5):
        self.t = t0
        self.lo = lo
        self.hi = hi
        self.patience = patience
        self.decay = decay
        self.growth = growth
        self.best = -np.inf
        self.wait = 0

    def update(self, hv):
        if hv > self.best + 1e-8:
            self.best = hv
            self.wait = 0
            self.t = max(self.lo, self.t * self.decay)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.t = min(self.hi, self.t * self.growth)
                self.wait = 0
        return self.t


def guided_init(imp, legal, n_drop, n, block, n_cands, temperature):
    agg = np.max(imp, axis=0)
    prob = softmax(-agg[legal] / max(temperature, 1e-6))
    dim = imp.shape[1]
    cands, seen = [], set()
    for _ in range(n_cands * 20):
        if len(cands) >= n_cands:
            break
        sel = np.random.choice(len(legal), size=n_drop, replace=False, p=prob)
        lst = [False] * dim
        for s in sel:
            lst[legal[s]] = True
        key = tuple(lst)
        if key in seen:
            continue
        seen.add(key)
        cands.append(from_list(lst, n, block))
    return cands


def tail_mask(n, keep, n_drop, block):
    layers = [i for i in range(n) if i not in keep]
    dim = n if block else 2 * n
    mask = [False] * dim
    if len(layers) == 0:
        raise SystemExit("no layer left to prune")
    if block:
        if len(layers) < n_drop:
            raise SystemExit(f"need {n_drop} blocks, only {len(layers)} are free")
        for i in layers[-n_drop:]:
            mask[i] = True
        return mask
    for i in reversed(layers):
        if sum(mask) >= n_drop:
            break
        mask[i] = True
        if sum(mask) >= n_drop:
            break
        mask[i + n] = True
    if sum(mask) != n_drop:
        raise SystemExit(f"need {n_drop} sub-layers, only {sum(mask)} fit the keep list")
    return mask


def random_init(n, keep, n_drop, block, n_cands, max_mutations, banned):
    base = tail_mask(n, keep, n_drop, block)
    legal = set(legal_positions(n, keep, block))
    cands, seen = [], set(banned)
    for _ in range(n_cands * 20):
        if len(cands) >= n_cands:
            break
        lst = list(base)
        nf = min(random.randint(1, max_mutations), random.randint(1, max_mutations))
        true_idx = [i for i, v in enumerate(lst) if v]
        false_idx = [i for i, v in enumerate(lst) if (not v) and i in legal]
        if len(true_idx) < nf or len(false_idx) < nf:
            break
        for i in random.sample(true_idx, nf):
            lst[i] = False
        for i in random.sample(false_idx, nf):
            lst[i] = True
        key = tuple(lst)
        if key in seen:
            continue
        seen.add(key)
        cands.append(from_list(lst, n, block))
    return cands


def mutate(parent, imp, temperature, legal, n, block, max_mutations, focus):
    lst = to_list(parent, block)
    score = imp[focus] if focus is not None else np.max(imp, axis=0)
    legal = set(legal)
    false_pos = [i for i, v in enumerate(lst) if (not v) and i in legal]
    true_pos = [i for i, v in enumerate(lst) if v and i in legal]
    nf = min(random.randint(1, max_mutations), random.randint(1, max_mutations))
    for _ in range(nf):
        if not false_pos or not true_pos:
            break
        add_p = softmax(-score[false_pos] / max(temperature, 1e-6))
        add = false_pos[int(np.random.choice(len(false_pos), p=add_p))]
        rest_p = softmax(score[true_pos] / max(temperature, 1e-6))
        rem = true_pos[int(np.random.choice(len(true_pos), p=rest_p))]
        lst[add], lst[rem] = True, False
        false_pos.remove(add)
        false_pos.append(rem)
        true_pos.remove(rem)
        true_pos.append(add)
    return from_list(lst, n, block)


def crossover(a, b, n, block):
    l1 = to_list(a, block)
    l2 = to_list(b, block)
    target = sum(l1)
    agree_t, disagree = [], []
    for i, (x, y) in enumerate(zip(l1, l2)):
        if x and y:
            agree_t.append(i)
        elif x != y:
            disagree.append(i)
    need = target - len(agree_t)
    if need < 0 or need > len(disagree):
        return copy.deepcopy(random.choice([a, b]))
    child = [False] * len(l1)
    for i in agree_t:
        child[i] = True
    pick = set(random.sample(disagree, need)) if need else set()
    for i in disagree:
        child[i] = i in pick
    return from_list(child, n, block)


def evaluate(model, layers, cands, num_survive, proto, teacher, num_tokens):
    batch = sample_batch(proto, teacher, num_tokens)
    fits = []
    for cand in tqdm(cands, desc=f"{num_tokens} tok", leave=False):
        apply_mask(layers, cand)
        row = []
        for name in proto:
            b = batch[name]
            row.append(fitness(model, b["x"], b["y"], b["m"]))
        fits.append(row)
    ids = nsga_select(fits, num_survive)
    return [cands[i] for i in ids], [fits[i] for i in ids], cands, fits
