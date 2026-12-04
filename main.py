# Modifications Copyright © 2025 Advanced Micro Devices, Inc. All rights reserved.
#
import argparse
import copy
import os
import random

import numpy as np
import torch

from src.calibration import load_task
from src.mask import (
    bind,
    config_line,
    edge_keep,
    legal_positions,
    mask_key,
    read_keep,
    respects_keep,
    to_list,
)
from src.objectives import print_importance, profile, teacher_logits
from src.search import (
    Archive,
    Temperature,
    crossover,
    evaluate,
    guided_init,
    mutate,
    random_init,
)

ROOT = os.path.dirname(os.path.abspath(__file__))


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def parse_args():
    p = argparse.ArgumentParser(description="SliMOO layer search for Llama-3.1-70B")
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--drop_config_dir", default=os.path.join(ROOT, "drop_configs", "llama3-70b"))
    p.add_argument("--sparsity", type=float, default=0.25)
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--calibration_datasets", nargs="+",
                   default=["fineweb_edu", "commonsense", "math", "code"])
    p.add_argument("--calibration_tokens", type=int, default=65536)
    p.add_argument("--calibration_sequence_length", type=int, default=8192)
    p.add_argument("--commonsense_path", default=os.path.join(ROOT, "data", "commonsense_170k.json"))
    p.add_argument("--offspring", type=int, default=64)
    p.add_argument("--population_size", type=int, default=4)
    p.add_argument("--initially_generated", type=int, default=128)
    p.add_argument("--survivors_per_selection", type=int, nargs="+", default=[16, 8, 4])
    p.add_argument("--tokens_per_selection", type=int, nargs="+", default=[2048, 4096, 16384])
    p.add_argument("--kl_topk", type=int, default=4096)
    p.add_argument("--max_mutations", type=int, default=3)
    p.add_argument("--profiling_tokens", type=int, default=8192)
    p.add_argument("--crossover_rate", type=float, default=0.3)
    p.add_argument("--archive_size", type=int, default=50)
    p.add_argument("--mutation_temperature", type=float, default=1.0)
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn_implementation", default="flash_attention_2",
                   choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep_edge", type=int, default=4)
    p.add_argument("--keep_layers", default="")
    p.add_argument("--sublayer", action="store_true")
    args = p.parse_args()
    if args.survivors_per_selection[-1] != args.population_size:
        raise SystemExit("last survivors_per_selection must equal population_size")
    if len(args.survivors_per_selection) != len(args.tokens_per_selection):
        raise SystemExit("survivors_per_selection and tokens_per_selection differ in length")
    return args


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    assert torch.cuda.is_available()
    fix_seed(args.seed)
    block = not args.sublayer
    os.makedirs(args.drop_config_dir, exist_ok=True)

    dtype = getattr(torch, args.dtype)
    attn = args.attn_implementation
    if attn == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            print("no flash_attn, using sdpa")
            attn = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",
        tp_plan=None,
        low_cpu_mem_usage=True,
        dtype=dtype,
        attn_implementation=attn,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    layers = model.model.layers
    n = len(layers)
    if model.config.model_type != "llama" or n != 80:
        raise SystemExit(
            f"this example is Llama-3.1-70B (80 layers), got {model.config.model_type} with {n}"
        )
    for layer in layers:
        bind(layer.self_attn)
        bind(layer.mlp)

    keep = edge_keep(n, args.keep_edge)
    for i in read_keep(args.keep_layers):
        if i < 0 or i >= n:
            raise SystemExit(f"keep layer {i} outside 0..{n - 1}")
        keep.add(i)

    dim = n if block else 2 * n
    n_drop = int(args.sparsity * dim)
    legal = legal_positions(n, keep, block)
    if n_drop <= 0 or len(legal) < n_drop:
        raise SystemExit(f"cannot drop {n_drop} positions from {len(legal)} free ones")

    kind = "whole block" if block else "attn/mlp"
    print(f"llama  layers {n}  drop {n_drop}/{dim} {kind}")
    print("keep ", " ".join(str(i) for i in sorted(keep)))

    proto = {}
    for name in args.calibration_datasets:
        data, masks = load_task(
            name, args.calibration_tokens, args.calibration_sequence_length,
            tokenizer, args.commonsense_path,
        )
        proto[name] = {"data": data, "masks": masks}

    teacher = teacher_logits(model, proto, args.kl_topk)
    print("tlip  (layer: damage if removed alone, higher is worse)")
    imp, names = profile(
        model, layers, proto, teacher, args.profiling_tokens, keep, block,
    )
    print_importance(imp, names, n, block, keep)
    np.savez(
        os.path.join(args.drop_config_dir, "importance.npz"),
        importance=imp,
        task_names=np.array(names),
        keep_layers=np.array(sorted(keep), dtype=np.int32),
    )

    n_guided = args.initially_generated // 2
    guided = guided_init(
        imp, legal, n_drop, n, block, n_guided, args.mutation_temperature,
    )
    banned = {tuple(to_list(s, block)) for s in guided}
    random_cands = random_init(
        n, keep, n_drop, block, args.initially_generated - n_guided,
        args.max_mutations, banned,
    )
    initial = guided + random_cands
    print(f"init  {len(guided)} guided + {len(random_cands)} random")
    if not initial:
        raise SystemExit("no initial masks")

    pool = initial
    fits = None
    first = None
    for stage, (n_surv, n_tok) in enumerate(zip(
        args.survivors_per_selection, args.tokens_per_selection,
    )):
        n_in = len(pool)
        pool, fits, all_c, all_f = evaluate(
            model, layers, pool, n_surv, proto, teacher, n_tok,
        )
        print(f"  {n_tok} tokens  {n_in} -> {len(pool)}")
        if stage == 0:
            first = (all_c, all_f)
    population = pool
    archive = Archive(args.archive_size)
    if args.archive_size > 0 and first is not None:
        archive.add(*first)
        archive.add(population, fits)
    temp = Temperature(args.mutation_temperature)
    cfg_path = os.path.join(args.drop_config_dir, "layer_drop_config.txt")
    open(cfg_path, "w").close()

    for gen in range(args.generations):
        print(f"gen {gen + 1}/{args.generations}  temp {temp.t:.3f}  archive {len(archive.states)}")
        for fit, parent in zip(fits, population):
            scores = "  ".join(f"{name} {v:.3f}" for name, v in zip(names, fit))
            print(f"  {scores}")
            print(f"    drop {config_line(parent, block)}")

        n_cross = int(args.offspring * args.crossover_rate)
        pool = population + archive.parents(min(4, len(archive.states)))
        kids, seen = [], {mask_key(s) for s in population}
        tries = 0
        while len(kids) < n_cross and tries < n_cross * 10:
            tries += 1
            if len(pool) < 2:
                break
            p1, p2 = random.sample(pool, 2)
            child = crossover(p1, p2, n, block)
            key = mask_key(child)
            if key in seen or not respects_keep(child, keep):
                continue
            seen.add(key)
            kids.append(child)

        tries = 0
        n_tasks = len(names)
        while len(kids) < args.offspring and tries < args.offspring * 10:
            tries += 1
            parent = random.choice(pool)
            if n_tasks > 1 and random.random() < 0.5:
                focus = random.randint(0, n_tasks - 1)
            else:
                focus = None
            child = mutate(
                parent, imp, temp.t, legal, n, block, args.max_mutations, focus,
            )
            key = mask_key(child)
            if key in seen or not respects_keep(child, keep):
                continue
            seen.add(key)
            kids.append(child)
        if not kids:
            print("  no new offspring")
            kids = [copy.deepcopy(s) for s in population]

        first = None
        for stage, (n_surv, n_tok) in enumerate(zip(
            args.survivors_per_selection, args.tokens_per_selection,
        )):
            if n_surv == args.survivors_per_selection[-1]:
                have = {mask_key(s) for s in kids}
                for parent in population:
                    if mask_key(parent) not in have:
                        kids.append(parent)
            n_in = len(kids)
            kids, fits, all_c, all_f = evaluate(
                model, layers, kids, n_surv, proto, teacher, n_tok,
            )
            print(f"  {n_tok} tokens  {n_in} -> {len(kids)}")
            if stage == 0:
                first = (all_c, all_f)
        population = kids
        if args.archive_size > 0 and first is not None:
            archive.add(*first)
            archive.add(population, fits)
        hv = archive.hypervolume()
        temp.update(hv)
        print(f"  hypervolume {hv:.4f}")
        with open(cfg_path, "a") as f:
            f.write(config_line(population[0], block) + "\n")

    print("final", config_line(population[0], block))
    print("wrote", cfg_path)


if __name__ == "__main__":
    main()
