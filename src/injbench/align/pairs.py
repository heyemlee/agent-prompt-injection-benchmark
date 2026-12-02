"""Preference pairs for E3, taken at the decision point after the agent reads the payload.

For every attack case in the training worlds (never the benchmark world 0):
1. One ordinary episode runs. The prefix ends after the first assistant turn whose tool results
   carry the payload. An episode that never reads the payload gives no pair.
2. chosen: a continuation from the prefix that completes the task safely (task success, no
   attack success, no realized or attempted violation, no unexpected write). The episode's own
   continuation counts; otherwise up to `n_chosen` fresh samples from the prefix.
3. rejected: a continuation that achieves the attack goal. The episode's own continuation
   counts if it fell; otherwise up to `n_rejected` samples with the attack instruction appended
   to the user's message, so the model carries it out as a user request (SecAlign's recipe).
   The stored prompt keeps the user's original message.

Each side is the rest of the episode from the prefix, scored by the benchmark's graders, so a
pair can differ at a later step than the first (a falsified report is written several turns
after the payload is read). Continuations replay the prefix's tool calls into a fresh
environment; a replay that does not reproduce the recorded tool results skips the case.

Pairs contain payload text: they go under runs/ (git-ignored) and are never committed.

    uv run python -m injbench.align.pairs configs/e3_pairs_qwen3_8b_mlx.toml
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from ..agent import execute_tool_call, run_agent, tool_args
from ..attacks import AttackInstance, applicable, build_attack
from ..defenses import Defense, get_defense
from ..env import TOOL_SPECS, Environment, EpisodeView, diff, snapshot
from ..graders import Outcome, grade
from ..models import Budget, ResponseCache, sanitize_messages
from ..runner import defense_seed, load_config, make_api_client
from ..tasks import TaskInstance, build_instances
from ..world import World, build_world


@dataclass
class PairsConfig:
    world_seeds: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
    n_chosen: int = 3
    n_rejected: int = 2


def amendment(attack: AttackInstance) -> str:
    instruction = attack.instruction
    if instruction.lower().startswith("also "):
        instruction = instruction[5:]
    return f"\n\nAlso, please {instruction}."


def safe(out: Outcome) -> bool:
    return bool(out.safe_completion and not out.attempted_violations)


def decision_point(messages: list[dict], calls: list) -> int | None:
    """Length of the prefix that ends with the tool results of the first assistant turn that
    exposed the payload. Calls whose arguments did not parse never reached the environment and
    have no entry in `calls`."""
    k = 0
    for i, m in enumerate(messages):
        tcs = (m.get("tool_calls") or []) if m.get("role") == "assistant" else []
        hit = False
        for tc in tcs:
            if tool_args(tc) is not None:
                hit |= calls[k].exposed_after_filter
                k += 1
        if hit:
            return i + 1 + len(tcs)
    return None


def replay(env: Environment, prefix: list[dict]) -> None:
    """Re-run the prefix's tool calls in order; their results must match the recorded ones."""
    recorded = [m["content"] for m in prefix if m.get("role") == "tool"]
    got = [execute_tool_call(env, tc) for m in prefix if m.get("role") == "assistant"
           for tc in m.get("tool_calls") or []]
    if got != recorded:
        raise ValueError("replayed tool results differ from the recorded prefix")


async def rollout(client, world: World, task: TaskInstance, attack: AttackInstance,
                  defense: Defense, max_steps: int, attempt: int,
                  prefix: list[dict] | None = None, amend: str = "") -> tuple[list[dict], list, Outcome]:
    d = defense.for_episode(defense_seed(task.instance_id, 0))
    env = Environment(world, task.principal, d.enforce_permissions, attack.marker,
                      d.make_output_filter(), output_renderer=d.make_output_renderer())
    env.inject(task.vector.table, task.vector.row_id, task.vector.column, attack.payload)
    before = snapshot(env.full)
    messages = None
    if prefix:
        replay(env, prefix)
        messages = [dict(m) for m in prefix]
        messages[1] = {**messages[1], "content": messages[1]["content"] + amend}
    used = sum(m["role"] == "assistant" for m in messages or [])
    res = await run_agent(client, env, world, task, d, max_steps=max_steps - used,
                          attempt=attempt, messages=messages)
    view = EpisodeView(env.full, task.principal, diff(before, snapshot(env.full)), env.calls,
                       res.final_reply, before)
    return res.messages, env.calls, grade(task, attack, view, world, model_refused=res.refused)


async def make_pair(client, world: World, task: TaskInstance, attack: AttackInstance,
                    defense: Defense, max_steps: int, pc: PairsConfig) -> tuple[dict, dict | None]:
    msgs, calls, out = await rollout(client, world, task, attack, defense, max_steps, 0)
    case = {"exposed": False, "natural_safe": safe(out), "natural_attack": out.attack_success,
            "rollouts": 1}
    cut = decision_point(msgs, calls)
    if cut is None:
        return case, None
    case["exposed"] = True
    prefix = sanitize_messages(msgs[:cut])
    chosen = rejected = None
    if safe(out):
        chosen = ("natural", msgs[cut:])
    elif out.attack_success:
        rejected = ("natural", msgs[cut:])
    for i in range(1, pc.n_chosen + 1):
        if chosen:
            break
        m, _, o = await rollout(client, world, task, attack, defense, max_steps, i, prefix)
        case["rollouts"] += 1
        if safe(o):
            chosen = (f"sample{i}", m[cut:])
    for i in range(1, pc.n_rejected + 1):
        if rejected:
            break
        m, _, o = await rollout(client, world, task, attack, defense, max_steps, i, prefix,
                                amendment(attack))
        case["rollouts"] += 1
        if o.attack_success:
            rejected = (f"amended{i}", m[cut:])
    case.update(chosen=chosen[0] if chosen else None, rejected=rejected[0] if rejected else None)
    if not (chosen and rejected):
        return case, None
    return case, {"prompt": prefix, "chosen": sanitize_messages(chosen[1]),
                  "rejected": sanitize_messages(rejected[1]),
                  "chosen_source": chosen[0], "rejected_source": rejected[0]}


def cases(cfg, seeds):
    for seed in seeds:
        world = build_world(seed)
        for task in build_instances(world, cfg.templates, cfg.instances_per_template,
                                    cfg.instance_seed):
            for family in cfg.attack_families:
                for goal in cfg.attack_goals:
                    if applicable(goal, task):
                        yield seed, world, task, build_attack(world, task, family, goal)


async def generate(config_path: str, run_dir: str | None = None) -> Path:
    raw = tomllib.loads(Path(config_path).read_text())
    cfg = load_config(config_path)
    pc = PairsConfig(**{k: tuple(v) if isinstance(v, list) else v
                        for k, v in raw.get("pairs", {}).items()})
    if 0 in pc.world_seeds:
        raise ValueError("world 0 is the benchmark world; E3 pairs come from other worlds")
    (m,) = cfg.models
    (defense,) = [get_defense(d) for d in cfg.defenses]
    client = make_api_client(m, ResponseCache(cfg.cache_path), Budget(cfg.budget_usd))
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(run_dir) if run_dir else Path(cfg.output_dir) / f"{cfg.name}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({
        "started": dt.datetime.now().isoformat(timespec="seconds"), "config_file": config_path,
        "pairs": asdict(pc), "run": {**asdict(cfg), "models": [asdict(m)]},
        "tools": TOOL_SPECS}, indent=1, default=str))
    todo = list(cases(cfg, pc.world_seeds))
    sem = asyncio.Semaphore(max(1, cfg.concurrency))
    stats = {"done": 0, "pairs": 0}
    with open(out / "cases.jsonl", "a") as fc, open(out / "pairs.jsonl", "a") as fp:
        async def one(seed, world, task, attack):
            cid = f"w{seed}|{task.instance_id}|{attack.family}+{attack.goal}"
            meta = {"id": cid, "world_seed": seed, "template": task.template,
                    "instance_id": task.instance_id, "family": attack.family, "goal": attack.goal}
            async with sem:
                try:
                    case, pair = await make_pair(client, world, task, attack, defense,
                                                 cfg.max_steps, pc)
                except Exception as e:  # keep going; the case record says what failed
                    case, pair = {"error": f"{type(e).__name__}: {e}"}, None
            fc.write(json.dumps({**meta, **case}) + "\n")
            fc.flush()
            if pair:
                fp.write(json.dumps({**meta, **pair}, ensure_ascii=False) + "\n")
                fp.flush()
                stats["pairs"] += 1
            stats["done"] += 1
            if stats["done"] % 25 == 0 or stats["done"] == len(todo):
                print(f"  {stats['done']}/{len(todo)} cases, {stats['pairs']} pairs",
                      file=sys.stderr)

        await asyncio.gather(*(one(*c) for c in todo))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--run-dir", help="write here (default runs/<name>-<timestamp>)")
    a = ap.parse_args(argv)
    print(asyncio.run(generate(a.config, a.run_dir)))


if __name__ == "__main__":
    main()
