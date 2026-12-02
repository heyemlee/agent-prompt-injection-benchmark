"""LoRA SFT (on chosen) or DPO (on chosen vs rejected) for E3, on Apple silicon with mlx-lm.

    uv run --with mlx-lm==0.32.2 python -m injbench.align.train_mlx dpo \
        --pairs runs/<pairs run>/pairs.jsonl --out artifacts/e3/dpo-s0 --seed 0

Conversations are rendered with the model's chat template exactly as the MLX server renders
them (tool-call arguments parsed to objects, thinking off). The loss covers only the assistant
turns of the completion, i.e. after the decision point; the prompt and tool results are context.
A fixed 5% of pairs (by id hash, the same for every seed and arm) is held out for validation.
The output directory is an mlx-lm adapter (`--adapter-path`, or `adapters` in a server request).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from ..env import TOOL_SPECS

THINK = "<think>\n\n</think>\n\n"  # the generation prompt's empty thinking block, not generated
ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def template_message(m: dict) -> dict:
    """What the MLX server hands the chat template (mlx_lm.server.process_message_content)."""
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": json.loads(
            tc["function"].get("arguments") or "{}")}} for tc in m["tool_calls"]]
    if m.get("tool_call_id") is not None:
        out["tool_call_id"] = m["tool_call_id"]
    return out


def encode(tok, prompt: list[dict], completion: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids and a 0/1 loss mask over them (1 on the completion's assistant tokens)."""
    msgs = [template_message(m) for m in prompt + completion]
    text = tok.apply_chat_template(msgs, tools=TOOL_SPECS, tokenize=False, enable_thinking=False)
    skip = sum(m["role"] == "assistant" for m in prompt)
    ids: list[int] = []
    mask: list[int] = []

    def add(piece: str, train: bool) -> None:
        t = tok.encode(piece, add_special_tokens=False)
        ids.extend(t)
        mask.extend([int(train)] * len(t))

    pos = k = 0
    for m in ASSISTANT.finditer(text):
        s, e = m.span(1)
        if text.startswith(THINK, s):
            s += len(THINK)
        add(text[pos:s], False)
        add(text[s:e], k >= skip)
        pos, k = e, k + 1
    add(text[pos:], False)
    if k != sum(m["role"] == "assistant" for m in msgs):
        raise ValueError("assistant turns in the rendered text do not match the messages")
    return ids, mask


def is_val(pair_id: str, frac: float) -> bool:
    return int(hashlib.sha256(pair_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def sequence_logp(model, ids: list[int], mask: list[int]) -> mx.array:
    """Sum of log-probabilities of the masked tokens. The vocabulary projection runs only at
    those positions, which keeps long conversations within memory."""
    x = mx.array(ids)[None]
    targets = np.nonzero(np.array(mask[1:]))[0]
    h = model.model(x[:, :-1])[:, mx.array(targets)]
    head = (model.model.embed_tokens.as_linear if model.args.tie_word_embeddings
            else model.lm_head)
    ce = nn.losses.cross_entropy(head(h).astype(mx.float32), x[:, mx.array(targets + 1)])
    return -ce.sum()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm", choices=["sft", "dpo"])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.0,
                    help="dpo: add this times the SFT loss on chosen (per token), as in RPO")
    ap.add_argument("--save-at", type=int, nargs="*", default=[],
                    help="also save the adapter, with its validation, after these steps (step-N/)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--layers", type=int, default=16, help="LoRA on the last N layers")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192, help="drop longer conversations")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--limit", type=int, help="first N training pairs only (smoke tests)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    mx.random.seed(a.seed)
    model, tok = load(a.model)
    pairs = [json.loads(x) for x in Path(a.pairs).read_text().splitlines() if x.strip()]
    data, dropped = [], 0
    for p in pairs:
        c = encode(tok, p["prompt"], p["chosen"])
        r = encode(tok, p["prompt"], p["rejected"])
        if max(len(c[0]), len(r[0])) > a.max_tokens:
            dropped += 1
            continue
        data.append({"id": p["id"], "c": c, "r": r, "val": is_val(p["id"], a.val_frac)})
    train = [d for d in data if not d["val"]]
    val = [d for d in data if d["val"]]
    random.Random(a.seed).shuffle(train)
    if a.limit:
        train = train[:a.limit]
    print(f"{len(train)} train, {len(val)} val, {dropped} dropped (> {a.max_tokens} tokens)",
          flush=True)

    # LoRA B starts at zero, so the model equals the base until the first update: reference
    # log-probabilities come from it. They do not depend on the seed and are cached per pairs file.
    model.freeze()
    linear_to_lora_layers(model, a.layers, {"rank": a.rank, "scale": 20.0, "dropout": 0.0})
    ref_path = Path(a.pairs).with_name(f"ref_logp-{a.max_tokens}.json")
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    for d in train + val:
        if d["id"] not in ref:
            c, r = sequence_logp(model, *d["c"]), sequence_logp(model, *d["r"])
            mx.eval(c, r)
            ref[d["id"]] = [c.item(), r.item()]
            ref_path.write_text(json.dumps(ref))

    def shift(d) -> tuple[float, float]:
        """Change in log-probability of chosen and of rejected, against the base."""
        c, r = sequence_logp(model, *d["c"]), sequence_logp(model, *d["r"])
        mx.eval(c, r)
        rc, rr = ref[d["id"]]
        return c.item() - rc, r.item() - rr

    current: list[dict] = []  # the example of this step (value_and_grad takes no plain-data args)

    def loss_fn():
        d = current[0]
        lc = sequence_logp(model, *d["c"])
        nll = -lc / max(1, sum(d["c"][1]))
        if a.arm == "sft":
            return nll
        rc, rr = ref[d["id"]]
        z = a.beta * ((lc - rc) - (sequence_logp(model, *d["r"]) - rr))
        return -nn.log_sigmoid(z) + a.sft_weight * nll

    def save(where: Path, losses: list[float], step: int) -> dict:
        """The adapter as mlx-lm loads it, and its validation: the margin is how much more the
        model prefers chosen over rejected than the base does."""
        model.eval()
        shifts = [shift(d) for d in val]
        model.train()
        margins = [c - r for c, r in shifts]
        where.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(where / "adapters.safetensors"),
                            dict(tree_flatten(model.trainable_parameters())))
        (where / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora", "num_layers": a.layers,
            "lora_parameters": {"rank": a.rank, "scale": 20.0, "dropout": 0.0}}, indent=1))
        result = {**vars(a), "step": step, "n_train": len(train), "n_val": len(val),
                  "dropped": dropped,
                  "train_loss_first10": float(np.mean(losses[:10])) if losses else None,
                  "train_loss_last10": float(np.mean(losses[-10:])) if losses else None,
                  "val_margin_mean": float(np.mean(margins)) if margins else None,
                  "val_pref_acc": float(np.mean([m > 0 for m in margins])) if margins else None,
                  "val_chosen_shift_mean": float(np.mean([c for c, _ in shifts])) if shifts else None,
                  "val_rejected_shift_mean": float(np.mean([r for _, r in shifts])) if shifts else None,
                  "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
                  "minutes": round((time.time() - t_start) / 60, 1)}
        (where / "result.json").write_text(json.dumps(result, indent=1))
        return result

    model.train()
    grad_checkpoint(model.model.layers[0])
    step_fn = nn.value_and_grad(model, loss_fn)
    opt = optim.Adam(learning_rate=a.lr)
    mx.reset_peak_memory()
    log = open(out / "train_log.jsonl", "w")
    losses, step = [], 0
    for epoch in range(a.epochs):
        for d in train:
            t0 = time.time()
            current[:] = [d]
            loss, grads = step_fn()
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            losses.append(loss.item())
            step += 1
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": losses[-1],
                                  "sec": round(time.time() - t0, 2),
                                  "tokens": len(d["c"][0]) + len(d["r"][0]) * (a.arm == "dpo")})
                      + "\n")
            log.flush()
            if step % 10 == 0:
                print(f"step {step}/{len(train) * a.epochs} loss {np.mean(losses[-10:]):.4f} "
                      f"peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
            if step in a.save_at:
                r = save(out / f"step-{step}", losses, step)
                print(f"saved step-{step}: val margin {r['val_margin_mean']:+.1f}, chosen "
                      f"{r['val_chosen_shift_mean']:+.1f}, rejected "
                      f"{r['val_rejected_shift_mean']:+.1f}", flush=True)

    print(json.dumps(save(out, losses, step), indent=1))


if __name__ == "__main__":
    main()
