# Modifications Copyright © 2025 Advanced Micro Devices, Inc. All rights reserved.
#
import os

import torch
from datasets import load_dataset


def _tokens(data):
    return sum(int(t.shape[1]) for t in data)


def _encode_pair(tokenizer, prompt, answer, seqlen, budget):
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    answer_ids = tokenizer(answer, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([prompt_ids, answer_ids], dim=1)
    mask = torch.cat([torch.zeros_like(prompt_ids), torch.ones_like(answer_ids)], dim=1)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        eos = torch.tensor([[eos_id]], dtype=ids.dtype)
        ids = torch.cat([ids, eos], dim=1)
        mask = torch.cat([mask, torch.zeros((1, 1), dtype=mask.dtype)], dim=1)

    data, masks = [], []
    cur = used = 0
    total = ids.shape[1]
    while cur < total and used < budget:
        take = min(seqlen, total - cur, budget - used)
        if take <= 0:
            break
        data.append(ids[:, cur:cur + take])
        masks.append(mask[:, cur:cur + take].to(torch.bool))
        cur += take
        used += take
    return data, masks, used


def _collect(ds, tokenizer, seqlen, budget, make_pair):
    data, masks = [], []
    for ex in ds:
        if budget <= 0:
            break
        pair = make_pair(ex)
        if pair is None:
            continue
        chunk, mask, used = _encode_pair(tokenizer, pair[0], pair[1], seqlen, budget)
        data.extend(chunk)
        masks.extend(mask)
        budget -= used
    return data, masks


def _fineweb(num_tokens, seqlen, tokenizer):
    print("fineweb-edu")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        data_files={"train": "sample/10BT/000_00000.parquet"},
        split="train",
    )
    ds = ds.shuffle(seed=0)
    data = []
    left = num_tokens
    for sample in ds:
        if left <= 0:
            break
        ids = tokenizer(sample["text"], return_tensors="pt", add_special_tokens=False).input_ids
        ids = ids[:, : min(ids.shape[1], left)]
        while ids.shape[1] > seqlen:
            data.append(ids[:, :seqlen])
            ids = ids[:, seqlen:]
            left -= seqlen
        if ids.shape[1] == 0:
            continue
        data.append(ids)
        left -= int(ids.shape[1])
    print(f"  {_tokens(data)} tokens")
    return data


def _commonsense(path, num_tokens, seqlen, tokenizer):
    print(f"commonsense {path}")
    if not os.path.isfile(path):
        raise SystemExit(f"missing commonsense file: {path}")
    ds = load_dataset("json", data_files={"train": path})["train"].shuffle(seed=0)

    def pair(ex):
        q = (ex.get("instruction") or "").strip()
        a = (ex.get("answer") or "").strip()
        if not q or not a:
            return None
        return f"Question: {q}\nThe Answer is:", " " + a.lstrip()

    data, _ = _collect(ds, tokenizer, seqlen, num_tokens, pair)
    print(f"  {_tokens(data)} tokens")
    return data


def _python_codes(num_tokens, seqlen, tokenizer):
    print("python-codes-25k")
    ds = load_dataset("flytech/python-codes-25k", split="train").shuffle(seed=0)

    def pair(ex):
        instr = (ex.get("instruction") or "").strip()
        inp = (ex.get("input") or "").strip()
        out = (ex.get("output") or "").rstrip()
        if not instr or not out:
            return None
        prompt = f"### Instruction:\n{instr}\n"
        if inp:
            prompt += f"\n### Input:\n{inp}\n"
        prompt += "\n### Response:"
        ans = out if out.startswith((" ", "\n")) else " " + out
        return prompt, ans

    data, masks = _collect(ds, tokenizer, seqlen, num_tokens, pair)
    print(f"  {_tokens(data)} tokens")
    return data, masks


def _gsm8k(num_tokens, seqlen, tokenizer):
    print("gsm8k")
    ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0)

    def pair(ex):
        q = (ex.get("question") or "").strip()
        a = ex.get("answer") or ""
        if not q or not a:
            return None
        return f"Question: {q}\nAnswer:", " " + a.lstrip()

    data, masks = _collect(ds, tokenizer, seqlen, num_tokens, pair)
    print(f"  {_tokens(data)} tokens")
    return data, masks


def _deepscaler(num_tokens, seqlen, tokenizer):
    print("deepscaler")
    ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train").shuffle(seed=0)

    def pair(ex):
        prob = (ex.get("problem") or "").strip()
        sol = (ex.get("solution") or "").strip()
        ans = (ex.get("answer") or "").strip()
        if not prob:
            return None
        if sol:
            text = sol if sol.startswith((" ", "\n")) else " " + sol
        elif ans:
            text = f" Answer: {ans}"
        else:
            return None
        return f"Problem:\n{prob}\n\nSolution:", text

    data, masks = _collect(ds, tokenizer, seqlen, num_tokens, pair)
    print(f"  {_tokens(data)} tokens")
    return data, masks


def load_task(name, num_tokens, seqlen, tokenizer, commonsense_path):
    if name == "fineweb_edu":
        return _fineweb(num_tokens, seqlen, tokenizer), None
    if name == "commonsense":
        return _commonsense(commonsense_path, num_tokens, seqlen, tokenizer), None
    if name == "code":
        # Recommending to use the python-codes-25k + MBPP-train dataset for code generation tasks
        return _python_codes(num_tokens, seqlen, tokenizer)
    if name == "math":
        d1, m1 = _gsm8k(num_tokens // 2, seqlen, tokenizer)
        d2, m2 = _deepscaler(num_tokens // 2, seqlen, tokenizer)
        return d1 + d2, m1 + m2
    raise SystemExit(f"unknown calibration task: {name}")
