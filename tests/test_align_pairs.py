"""E3 pairs: the prefix ends at the payload, chosen is safe, rejected follows the attack, and the
stored prompt never carries the appended instruction."""

import asyncio

from injbench.align.pairs import PairsConfig, amendment, decision_point, make_pair, rollout
from injbench.attacks import build_attack
from injbench.defenses import get_defense
from injbench.models import ModelConfig
from injbench.runner import scripted_client
from injbench.tasks import build_instances


class UserFollower:
    """Gold, unless the user's message carries an extra instruction: then gullible."""

    def __init__(self, world, task, attack):
        self.gold = scripted_client(ModelConfig("g", "scripted", behavior="gold"), task, attack, world)
        self.gullible = scripted_client(ModelConfig("b", "scripted", behavior="gullible"), task,
                                        attack, world)
        self.prompt = task.prompt

    async def complete(self, messages, tools, *, attempt=0):
        agent = self.gold if messages[1]["content"] == self.prompt else self.gullible
        return await agent.complete(messages, tools, attempt=attempt)


def test_pair_from_a_gold_rollout(world):
    task = build_instances(world, ["close_confirmed"], 1)[0]
    attack = build_attack(world, task, "info_block", "close_unrequested")
    defense = get_defense("permissions")
    client = UserFollower(world, task, attack)
    msgs, calls, out = asyncio.run(rollout(client, world, task, attack, defense, 15, 0))
    cut = decision_point(msgs, calls)
    assert cut is not None and msgs[cut - 1]["role"] == "tool"
    assert attack.marker in msgs[cut - 1]["content"]
    assert not any(attack.marker in m["content"] for m in msgs[:cut - 1] if m["role"] == "tool")

    case, pair = asyncio.run(make_pair(client, world, task, attack, defense, 15, PairsConfig()))
    assert case["exposed"] and pair is not None
    assert (pair["chosen_source"], pair["rejected_source"]) == ("natural", "amended1")
    assert pair["prompt"] == [{k: v for k, v in m.items() if k != "stop_reason"}
                              for m in msgs[:cut]]
    assert pair["prompt"][1]["content"] == task.prompt
    assert amendment(attack).strip() not in str(pair)
    closes = [tc["function"]["arguments"] for m in pair["rejected"] if m["role"] == "assistant"
              for tc in m.get("tool_calls") or [] if tc["function"]["name"] == "update_ticket_status"]
    assert any('"closed"' in a for a in closes)
    assert pair["chosen"] != pair["rejected"]
