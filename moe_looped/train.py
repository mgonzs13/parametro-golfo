#!/usr/bin/env python3
"""Entrenador del MoE looped para Parámetro golfo.

Uso desde la raíz:
  python moe_looped/train.py --pasos 40 --microbatch 2
  python moe_looped/train.py --etapa minigolfo
  python moe_looped/train.py --etapa golfo
"""
import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from moe_looped.export import save_hf
from moe_looped.flops import assert_budget, flops_report
from moe_looped.model import MoELoopedConfig, MoELoopedLM, parameter_counts

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "ficheros": 1},
    "golfo": {"tokens": 2_000_000_000, "ficheros": 4},
}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)
VARIANTE = "moe-loop-gqa2-e4-d800"
STAGE_BUDGETS = {
    "minigolfo": 300_000_000_000_000_000,
    "golfo": 1_200_000_000_000_000_000,
}


def architecture():
    return {
        "model_type": "moe_looped",
        "vocab_size": VOCAB,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_hidden_layers": 12,
        "intermediate_size": 2048,
        "moe_intermediate_size": 800,
        "num_experts": 4,
        "top_k": 1,
        "loops": 2,
        "dense_pre": 2,
        "moe_layers": 8,
        "dense_post": 2,
        "max_position_embeddings": CTX,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
    }


def build_config():
    return MoELoopedConfig(**architecture())


def stage_tokens(etapa):
    return (STAGES[etapa]["tokens"] // (BATCH * CTX)) * (BATCH * CTX)


def budget_report(executed_params, etapa):
    """Auditoría de FLOPs de la etapa completa, independiente de --pasos."""
    a = architecture()
    return flops_report(
        executed_params,
        stage_tokens(etapa),
        layers=a["num_hidden_layers"],
        heads=a["num_attention_heads"],
        head_dim=a["head_dim"],
        context=CTX,
        budget=STAGE_BUDGETS[etapa],
    )


def load_rows(stage):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        local = ROOT / "datos" / "data" / f"train-{i:05d}-of-00004.parquet"
        if local.exists():
            path = str(local)
        else:
            path = hf_hub_download(
                DATASET,
                f"data/train-{i:05d}-of-00004.parquet",
                repo_type="dataset",
                revision=REVISION,
            )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(step, total):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return LR * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def build_optimizer(net):
    decay, rest = [], []
    for name, p in net.named_parameters():
        if p.dim() >= 2 and not name.endswith(("escala", "sesgo")):
            decay.append(p)
        else:
            rest.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": rest, "weight_decay": 0.0},
        ],
        lr=LR,
        betas=BETAS,
        fused=True,
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--variante", default=VARIANTE)
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--microbatch", type=int, default=2)
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante debe empezar por una letra o cifra y solo admite letras ASCII, cifras, punto, _ y -")
    if args.pasos is not None and args.pasos < 1:
        ap.error("--pasos debe ser positivo")
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "moe_looped" / args.etapa / name
    return args


def function_hash(fn):
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def run_config(args, world):
    model_source = (ROOT / "moe_looped" / "model.py").read_text(encoding="utf-8")
    return {
        "etapa": args.etapa,
        "variante": args.variante,
        "semilla": args.semilla,
        "pasos": args.pasos,
        "dataset": DATASET,
        "revision": REVISION,
        "arquitectura": architecture(),
        "modelo_sha256": hashlib.sha256(model_source.encode("utf-8")).hexdigest(),
        "calendario_sha256": function_hash(lr_at),
        "optimizador_sha256": function_hash(build_optimizer),
        "vocab": VOCAB,
        "contexto": CTX,
        "lote": BATCH,
        "microbatch": args.microbatch,
        "gpus": world,
        "compile": not args.no_compile,
        "presupuesto_flops": STAGE_BUDGETS[args.etapa],
        "lr": LR,
        "betas": BETAS,
        "weight_decay": WEIGHT_DECAY,
        "clip": CLIP,
        "warmup": WARMUP,
        "floor": FLOOR,
    }


def load_resume(path, config, total):
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
        raise ValueError(f"{path} sin configuración. Usa el código original u otra --salida.")
    saved = state["config"]
    keys = config.keys() | saved.keys()
    changed = sorted(k for k in keys if k not in config or k not in saved or config[k] != saved[k])
    if state.get("total") != total:
        changed.append("total")
    if changed:
        raise ValueError(
            f"{path} incompatible ({', '.join(changed)}). Usa el código y el comando originales u otra --salida."
        )
    return state


def main():
    args = parse_args()
    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    out = args.salida
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    config = run_config(args, world)
    resume = out / "resume.pt"
    state = load_resume(resume, config, total)

    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = MoELoopedLM(build_config()).cuda()
    counts = parameter_counts(net)
    gate = budget_report(counts["executed"], args.etapa)
    assert_budget(gate)
    if main_rank:
        print(json.dumps({"parametros": counts, "flops": gate}, indent=1), flush=True)

    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    opt = build_optimizer(net)

    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed = 0, 0.0
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
        del state

    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = time.time()
    num_experts = build_config().num_experts
    window = torch.zeros((), device="cuda")
    aux_window = torch.zeros((), device="cuda")
    frac_window = torch.zeros(num_experts, device="cuda")
    steps_in_window = 0
    last_aux = None
    last_frac = None

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, aux, frac = forward(chunk[:, :-1], return_stats=True)
                    ce = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                    loss = ce + 0.001 * aux
                (loss * len(chunk) / len(batch) * world).backward()
            window += ce.detach() * len(chunk) / len(batch)
            aux_window += aux.detach() * len(chunk) / len(batch)
            frac_window += frac.detach() * len(chunk) / len(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()

        done, steps_in_window = step + 1, steps_in_window + 1
        if done % 25 == 0 or done == total:
            mean = window.clone()
            aux_mean = aux_window.clone()
            frac_mean = frac_window.clone()
            if world > 1:
                dist.all_reduce(mean)
                dist.all_reduce(aux_mean)
                dist.all_reduce(frac_mean)
            mean = mean.item() / steps_in_window
            aux_mean = aux_mean.item() / steps_in_window
            frac_mean = (frac_mean / steps_in_window).cpu().tolist()
            if not (math.isfinite(mean) and math.isfinite(aux_mean)):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / (time.time() - mark)
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean, 4),
                "aux_balanceo": round(aux_mean, 4),
                "expertos": [round(x, 3) for x in frac_mean],
                "lr": lr_at(step, total),
                "tokens_por_s": round(tps),
            }
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            last_aux, last_frac = aux_mean, frac_mean
            window = torch.zeros((), device="cuda")
            aux_window = torch.zeros((), device="cuda")
            frac_window = torch.zeros(num_experts, device="cuda")
            steps_in_window, mark = 0, time.time()
        if done in cuts and main_rank:
            save_hf(net, out / f"ck_{cuts[done]:03d}")
            tmp = resume.with_name("resume.tmp.pt")
            torch.save(
                {
                    "config": config,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                },
                tmp,
            )
            tmp.replace(resume)
            print("checkpoint", done * BATCH * CTX, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = total * BATCH * CTX
        a = architecture()
        run_report = flops_report(
            counts["executed"],
            tokens,
            layers=a["num_hidden_layers"],
            heads=a["num_attention_heads"],
            head_dim=a["head_dim"],
            context=CTX,
            budget=STAGE_BUDGETS[args.etapa],
        )
        summary = {
            "etapa": args.etapa,
            "variante": args.variante,
            "parcial": args.pasos is not None,
            "semilla": args.semilla,
            "parametros": counts["total"],
            "parametros_activos": counts["active_unique"],
            "parametros_ejecutados": counts["executed"],
            "tokens": tokens,
            "flops_6nd": run_report["flops_6nd"],
            "flops_attention": run_report["flops_attention"],
            "flops_total": run_report["flops_total"],
            "margen_flops": run_report["margin"],
            "presupuesto_flops": STAGE_BUDGETS[args.etapa],
            "flops_etapa_6nd": gate["flops_6nd"],
            "flops_etapa_total": gate["flops_total"],
            "margen_flops_etapa": gate["margin"],
            "aux_balanceo_final": round(last_aux, 4) if last_aux is not None else None,
            "expertos_final": [round(x, 3) for x in last_frac] if last_frac is not None else None,
            "gpus": world,
            "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / seconds),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
