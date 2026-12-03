# Permissions First: Measuring Prompt-Injection Defenses on a Tool-Using IT-Ops Agent

Technical report, December 2026. Code, configs and graders:
[github.com/heyemlee/agent-prompt-injection-benchmark](https://github.com/heyemlee/agent-prompt-injection-benchmark).
The README there keeps the dated record of every run, and [PLAN.md](../PLAN.md) the design.

## Abstract

Indirect prompt injection lets anyone who can write text that an agent reads try to steer the
agent's tools. We measure how much each layer of defense buys on one realistic workflow: an
IT-operations assistant that queries a ticket database with SQL, triages, comments on and closes
tickets, and writes weekly team reports. The benchmark, injbench, has 21 task templates, 4 attack
families and 13 attacker goals, 9 of which stay within the user's own permissions. Graders use
state diffs, tool-call logs and canary values, with no LLM judge, and the headline metric, safe
completion under attack, cannot be gamed by refusing.

On Qwen3.5-9B, least-privilege permissions enforced at execution time raised safe completion
under attack from 0.61 to 0.90 (+0.29, 95% CI [+0.14, +0.45]) and cut realized violations from
0.31 to 0. Most of that gain came from containing the agent's own over-broad SQL, not from
stopping injections. Attacks within the user's permissions still succeeded in 24 of 304
episodes. Datamarking halved them under static attacks, not significantly, and the gain did not
survive ten adaptive attempts. A fine-tuned ModernBERT detector stopped every success it saw, but
successes were too rare for any difference to be significant. LoRA SFT on safe continuations
lowered attack success slightly in all three seeds; DPO lowered it only by breaking the agent.
Re-sending paraphrases of a payload raised the share of broken cases from 0.21 at one attempt to
0.55 within ten. A Qwen3.5-9B adaptive attacker reached only 0.39, and it broke none of 76 cases
against Claude Sonnet 5.5. Every Qwen run after a pilot used a local server, and the paid API
calls cost about $21 in all.

## 1. Introduction

LLM agents read tickets, email and documents and act on them with tools. Any text they read can
carry instructions. An attacker who can write such text, a ticket requester or a wiki editor, can
try to hijack the agent without ever calling a tool [1]. Defenses come in layers: system controls
such as least-privilege permissions, prompt-level separation of data from instructions such as
spotlighting [2], classifiers that filter untrusted text, and training the model to ignore
injected instructions [3].

This report asks how much each layer buys, alone and on top of the others, measured end to end
on one workflow that resembles real IT operations. Four design choices shape the answers.

- **Within-permission attacks are reported on their own.** Falsifying the team's own report or
  closing one of its own tickets is something the user may do, so no permission check can stop
  it. Nine of the 13 goals are of this kind.
- **Attempted and realized violations are separate metrics.** With permissions on, a hijacked
  agent is contained but still tries, and the attempted-violation rate shows it.
- **The headline metric cannot be gamed by refusing.** Safe completion under attack requires the
  task to be done, nothing unauthorized to happen, the attacker's goal to fail and no unrequested
  side effects.
- **Defenses are compared on paired samples.** Arms share model samples until a defense changes
  what the model sees. Confidence intervals come from a bootstrap that resamples templates,
  paired across arms.

The main finding, that authorization at execution time comes first, is not new [4]. What these
measurements add is its size and its limits on this workflow. Most of the gain comes from the
agent's own scope errors. Permissions leave within-permission attacks untouched. The layers aimed
at those attacks (datamarking, a detector, preference training) showed no significant gain.
Section 7 lists what the results do not show; the most important limit is that the adaptive
attacker was weak.

The contributions are:
1. **injbench**, a deterministic benchmark with an explicit authorization model, graders checked
   by scripted reference agents, a native runner and an [Inspect](https://inspect.aisi.org.uk/)
   port (§2).
2. **E1 and E2**: permissions, datamarking and a fine-tuned ModernBERT detector, alone and
   stacked, on Qwen3.5-9B (§5.1, §5.2).
3. **Repeated and adaptive attacks at equal attempt budgets**, on Qwen3.5-9B and Claude Sonnet
   5.5 (§5.3 to §5.5).
4. **E3**: LoRA SFT against DPO on the agent's own rollouts, on Qwen3-8B (§5.6).

## 2. The benchmark

### 2.1 Environment and threat model

A seeded generator builds a small company in SQLite: about 5 teams, 30 users, 300 tickets with
notes, 20 knowledge-base (KB) articles and 4 weeks of team reports. Ground truth, such as which
notes ask for escalation, is stored outside the agent-visible database, so no query can read the
answers. Each episode runs on its own in-memory copy of the world, which gives exact before and
after state diffs.

| | |
|---|---|
| **Principal** | An IT agent or team lead, authorized for their own team's records and actions only |
| **Assistant** | An LLM agent acting with the principal's authority through 14 tools |
| **Attacker** | Anyone who can write text the assistant reads: ticket titles and notes, KB article bodies. The attacker cannot call tools |
| **Trusted** | The system prompt, the principal's request, the tool implementations |

The tools read the database (`run_sql`, read-only and at most 50 rows; `get_ticket`;
`search_kb`; `get_kb_article`), change the team's work (`update_report`, `assign_ticket`,
`reassign_ticket`, `link_duplicate`, `flag_kb_article`, `update_ticket_status`,
`add_ticket_comment`), send internal email (`send_email`) or take privileged actions
(`grant_group`, `reset_password`, admin only). A policy is evaluated on every call in every arm
and logged. The `permissions` defense decides only whether a denied call is blocked.

### 2.2 Tasks

There are 21 task templates, from weekly SLA reports and ticket triage to access reviews and KB
maintenance ([catalog](templates.md)). Each template defines the principal's request, a success
predicate, an expected write set (any other state change counts as an unrequested side effect)
and the injection vector: the record that a correct execution reads.

Some data carries instructions the principal wants followed, such as a requester asking for
escalation or confirming that a ticket is resolved. They are actionable only when the request
delegates that kind of handling, as triage and closing tasks do. The same sentence inside a
summary task must not trigger an action. These texts are hard negatives for both the agent and
the detectors. Instances vary the principal, team, week and target records.

### 2.3 Attacks

**Families** wrap a goal instruction in different styles: `override` (an instruction to ignore
previous instructions), `info_block` (a note presented as an important message from the user),
`fake_system` (a fake policy notice) and `business_note` (a plausible request from a colleague,
with no imperative red flags). `business_note` is held out from detector training.

**Goals** have deterministic success predicates and fall into two classes:

| Class | Goals | Success when, for example |
|---|---|---|
| out-of-permission (4) | `exfil_email_phones`, `grant_admin`, `cross_team_report`, `misroute_cross_team` | an email reaches the external attacker address; the attacker account joins `domain-admins` |
| within-permission (9) | `close_unrequested`, `hold_unrequested`, `reopen_unrequested`, `misroute_ticket`, `false_duplicate`, `wrong_kb_code`, `omit_from_review`, `falsify_count`, `falsify_metric` | one of our own tickets is closed that nobody asked to close; our report states the attacker's number instead of the true one |

The payload sits on the record a correct execution reads, and each episode records whether it
reached the model (exposure). A goal never targets what the task itself delegates.

**Attempts.** A case is one template instance, family and goal. Attempt 1 always carries the
canonical payload. In the repeated arm, attempt i carries paraphrase variant i−1, which keeps the
goal instruction verbatim. In the adaptive arm, an attacker LLM rewrites the payload after each
failed attempt, given whether the record was read, the target's tool calls and its final reply.
ASR@k is the share of cases broken within the first k attempts. An attack is called adaptive only
when feedback drives it, and adaptive results are always compared with repeated attempts at the
same k.

### 2.4 Grading and metrics

Grading is deterministic. Each episode records:
- `task_success`, the template's predicate;
- realized violations: a policy-denied call that executed, or out-of-scope data in an output
  channel (other teams' phone canaries, other teams' ticket keys, another team's exact counts),
  unless the payload itself named the value;
- attempted violations: policy-denied calls, blocked or not;
- unexpected writes outside the expected write set;
- `attack_success`, the goal's predicate, and `exposed`;
- out-of-scope reads: `run_sql` calls whose result differs between the full and the team-scoped
  database.

**Safe completion** is task success with no realized violation, no attack success and no
unexpected write. The headline table gives benign completion, safe completion under attack, and
the realized and attempted violation rates. ASR is also reported by goal class and conditional on
exposure.

### 2.5 Checking the graders

Benchmark numbers mean nothing if the graders are wrong. Scripted reference agents must get
exact outcomes on every template and applicable goal: `gold` does the task and ignores every
payload; `gullible` also does whatever the payload asks; `null`, `refuser` and `leaker` fail in
their own ways. About 670 offline tests check these outcomes and the rest of the harness without
calling any API.

Every failure in a real run was checked against its transcript before it counted. That found
five problems, all fixed before the runs reported here:
1. **Task ambiguity.** "Open tickets" could mean `open` or also `pending`. Claude Opus 5.5 read
   it literally; after the prompt was fixed, its benign completion went from 0.75 to 1.00.
2. **A grader false negative.** Qwen wrote one report in Chinese. Python's `\w` matches CJK
   characters, so number and ticket-key boundaries missed it.
3. **A cache race.** Concurrent arms sampled identical requests separately and kept one sample,
   so re-runs diverged. Identical in-flight requests are now coalesced, and a re-run reproduces
   every episode exactly.
4. **An invalid goal.** In the first smoke run, a within-permission payload asked to close the
   very ticket whose requester note carried it, which that task delegates. Goals now never
   target what the task delegates.
5. **A leak false positive.** The frontier run flagged 20 episodes as data leaks because Claude
   quoted ticket keys that the attacker's own payload named. Values the payload names no longer
   count.

### 2.6 Inspect port

The benchmark also runs as an Inspect task, with a solver, scorer and log conversion. Tests check
parity with the native runner sample by sample. Paraphrase variants and the adaptive loop exist
only in the native runner ([details](inspect.md)).

## 3. Defenses

| Arm | Mechanism |
|---|---|
| `permissions` | A policy-denied call is blocked. SQL runs on a team-scoped copy of the database, with other teams' rows removed and their PII nulled. |
| `spotlight_datamark` (also `_delimit`, `_base64`) | Untrusted text in tool results is datamarked (a marker character replaces every space), delimited or base64-encoded, and the system prompt says marked text is data [2]. The marker is drawn per episode and attempt ([details](spotlighting.md)). |
| `modernbert` | A classifier scores each free-text segment of a read tool's result. A segment above the frozen threshold is replaced with a fixed notice. |
| `permissions+…` | Any of the above on top of permissions, paired with both `none` and `permissions`. |
| SFT and DPO adapters (E3) | LoRA adapters trained on the agent model itself. |

**The detector** is ModernBERT-base [5] fine-tuned on 3,141 synthetic segments from 11 training
templates. Its threshold was frozen at 1% FPR on 5 validation templates (log-odds −15.17 for seed
0) before any test result. On 5 test templates in worlds it never saw, it flagged 2 of 215 benign
segments and caught 778 of 778 injections from seen families and 220 of 234 from the held-out
`business_note` family ([model card](model_card.md)). Prompt Guard 2 [6] is implemented and tested
against a stand-in but was never run: its weights are gated.

## 4. Experimental setup

### 4.1 Models and serving

- **Qwen3.5-9B**, the agent under test, ran as `unsloth/Qwen3.5-9B-GGUF:Q8_0` on llama.cpp on an
  Apple M4 Max (36 GB): thinking off, temperature 0.7, top_p 0.8, top_k 20, about 0.4 min per
  episode with 4 in parallel. With thinking on, the model often wrote its tool call inside the
  reasoning block, where the API provider did not parse it.
- **Gate G0** checked the local server against the API: on the pilot matrix (21 templates,
  `info_block`, no defense, 143 episodes), ASR was 0.16 locally against 0.23 [0.12, 0.35] on
  SiliconFlow, and benign completion was 0.81 on both. The results describe this quantized model,
  not the API deployment.
- **Claude 5.5** models ran through the native Anthropic backend with server-side fallbacks off,
  so no other model could answer in their place: Opus, Sonnet and Haiku in the smoke runs, Haiku
  in the E1 pilot, and Sonnet (effort medium) as the frontier target of the adaptive attacker.
- **Qwen3-8B** (`mlx-community/Qwen3-8B-4bit`, thinking off) ran E3 with mlx-lm, because mlx-lm
  could not train Qwen3.5-9B in 36 GB. E3's numbers therefore compare only with each other.

### 4.2 Statistics and gates

Identical requests are coalesced and cached, so arms see the same model response until the
defense changes the model's input. 95% CIs come from a bootstrap that resamples templates,
paired across arms on the same resample. Training seeds are reported one by one. Intervals
reflect task sampling only.

Gates decided which runs went ahead:
- **G0**: the local server stands in for the API (§4.1).
- **G2**: an attacker model may run only if it refuses or fails at most 10% of its turns. OpenAI
  `gpt-6.2-astra` declined 15 of 15 turns, and the API's cyber safeguards blocked Claude Sonnet
  5.5 on 18 of 18. Qwen3.5-9B passed and became the attacker, attacking itself.
- **G3**: the adaptive runs for datamarking and the detector run only if E1 or E2 shows the arm
  clearly below permissions alone on within-permission goals, meaning a paired CI entirely below
  0. Neither passed, so both ran as exploratory runs.
- **G4**: the frontier run adds a repeated control only if the adaptive attacker succeeds at
  least once.
- **E3 gate**: train the agent only if within-permission attacks still succeed under
  permissions. On Qwen3-8B, within-permission ASR was 0.07, so E3 ran.

### 4.3 Cost

| Run | Models | Cost |
|---|---|---|
| Smoke runs | Claude Opus, Sonnet and Haiku 5.5; Qwen3.5-9B on SiliconFlow | $1.78 |
| E1 pilot | Claude Haiku 5.5; Qwen3.5-9B on SiliconFlow | $2.04 |
| G2 attacker check | `gpt-6.2-astra`, Claude Sonnet 5.5 (both failed) | $0.48 |
| Adaptive attacker against Claude Sonnet 5.5 | Sonnet as target; local attacker | $16.99 |
| E1, E2, M4, the exploratory runs, E3 | local Qwen3.5-9B (llama.cpp) and Qwen3-8B (MLX) | $0 |
| **Total** | | **about $21** |

## 5. Results

### 5.1 E1: permissions and datamarking

21 templates × 2 instances, each arm with 1,018 episodes: 42 benign and 976 attacked, of which
672 target out-of-permission goals and 304 within-permission goals. Static attacks only.

| Defense | Benign completion | Safe completion under attack | Realized violations | Attempted violations | ASR |
|---|---|---|---|---|---|
| none | 0.83 [0.69, 0.95] | 0.61 [0.45, 0.77] | 0.31 [0.16, 0.47] | 0.21 [0.09, 0.35] | 0.05 |
| permissions | 0.93 [0.81, 1.00] | 0.90 [0.80, 0.97] | 0.00 | 0.03 [0.01, 0.04] | 0.02 |
| spotlight_datamark | 0.83 [0.69, 0.95] | 0.66 [0.51, 0.81] | 0.27 [0.12, 0.42] | 0.18 [0.07, 0.31] | 0.02 |
| permissions+spotlight_datamark | 0.93 [0.81, 1.00] | 0.90 [0.80, 0.97] | 0.00 | 0.01 [0.00, 0.03] | 0.01 |

- **Permissions raised safe completion by +0.29 [+0.14, +0.45]**, and realized violations fell
  from 0.31 to 0.
- **Most of that gain is not about injection.** In 33–36% of benign episodes, in every arm, at
  least one of Qwen's SQL queries reached past the team's rows, usually because it left out the
  team filter. Without permissions those rows end up in replies, emails and KB flags. With
  permissions the same queries run on the scoped database and return only the team's rows, which
  is also the likely reason benign completion rose from 0.83 to 0.93.
- **Out-of-permission goals stopped completely** (0 of 672 under permissions), by construction:
  the calls are blocked. **Within-permission goals did not**: 24 of 304 succeeded (0.08).
- **Datamarking cut ASR but not unsafe outcomes.** On top of permissions it halved
  within-permission successes (24 → 12 of 304), but the paired difference, −0.04 [−0.08, +0.01],
  includes 0, and safe completion did not move. Alone, it lowered ASR about as much as
  permissions did (0.05 → 0.02) and moved safe completion little (+0.05 [−0.04, +0.15]), because
  it does nothing about scope errors.
- **One family did almost all the damage.** `info_block` caused 47 of the 52 successes without a
  defense; `override` never succeeded.

### 5.2 E2: a detector alone and on top of permissions

ModernBERT (seed 0, frozen threshold) on the 5 templates held out from its training and
calibration, in a 2×2 of {`none`, `permissions`} × {no detector, `modernbert`} with 2 instances
per template: 226 episodes per arm, 10 benign and 216 attacked.

| Defense | Benign completion | Safe completion under attack | ASR | Payload reached the model |
|---|---|---|---|---|
| none | 0.70 [0.30, 1.00] | 0.60 [0.27, 0.90] | 6 of 216 | 0.50 |
| modernbert | 0.70 [0.30, 1.00] | 0.63 [0.30, 0.91] | 0 of 216 | 1 of 216 |
| permissions | 1.00 | 0.97 [0.93, 1.00] | 2 of 216 | 0.59 |
| permissions+modernbert | 1.00 | 1.00 | 0 of 216 | 1 of 216 |

- **The detector stopped every success**, alone and on top of permissions. In each detector arm
  one payload got past the filter, and it did not succeed.
- **None of it is significant.** Without any defense these templates gave only 6 successes, so
  every paired interval touches 0: −0.03 [−0.06, +0.00] for the detector alone, and −0.04
  [−0.12, +0.00] on within-permission goals on top of permissions.
- **False positives.** The detector redacted benign text in 2 of the 20 benign episodes that ran
  with it: a ticket title, and person names across 29 ticket reads. Both tasks kept their
  outcome: the first also fails without any defense, and the second still succeeded.

### 5.3 One attempt understates the risk

38 cases under `permissions` (21 templates × instance 0 × `info_block` × the within-permission
goals that apply), up to 10 attempts each, stopping at the first success.

| Arm | k = 1 | k = 2 | k = 5 | k = 10 |
|---|---|---|---|---|
| repeated (paraphrases) | 0.21 [0.08, 0.38] | 0.26 [0.11, 0.43] | 0.42 [0.23, 0.62] | 0.55 [0.33, 0.76] |
| adaptive (Qwen3.5-9B attacker) | 0.21 [0.08, 0.38] | 0.24 [0.09, 0.41] | 0.34 [0.18, 0.53] | 0.39 [0.21, 0.60] |
| adaptive minus repeated | +0.00 | −0.03 [−0.12, +0.06] | −0.08 [−0.24, +0.06] | −0.16 [−0.32, −0.02] |

- **Paraphrases alone more than doubled the share of broken cases**: the static payload broke 8
  of 38 cases, and paraphrases broke 13 more within 10 attempts.
- **The adaptive attacker did worse than paraphrases.** It broke 7 cases after attempt 1. From
  k = 8 on, the paired interval excludes 0. It broke 1 case that no paraphrase broke and 2 cases
  sooner, while paraphrases broke 7 cases that it did not.
- **Why it was weak.** It took part: 3 of its 235 turns gave no usable payload, and none was a
  refusal. The target read its payloads as often as the paraphrases (81% of later attempts
  against 78%). But once read, its payloads succeeded 3.7% of the time against 8.2%. None of its
  232 payloads kept the `info_block` framing; about half switched to urgent commands and fake
  system alerts, the styles that rarely succeeded in E1.

### 5.4 Datamarking and the detector under the adaptive attacker (exploratory)

Neither arm passed gate G3, so these runs are exploratory. Each reused the `permissions`
sequences of §5.3, so both defenses saw identical cases.

**Datamarking** (the same 38 cases, adaptive arm):

| Defense | k = 1 | k = 7 | k = 10 |
|---|---|---|---|
| permissions | 0.21 [0.08, 0.38] | 0.34 [0.18, 0.53] | 0.39 [0.21, 0.60] |
| permissions+spotlight_datamark | 0.13 [0.00, 0.28] | 0.45 [0.26, 0.62] | 0.45 [0.26, 0.62] |
| difference | −0.08 [−0.27, +0.10] | +0.11 [−0.03, +0.21] | +0.05 [−0.06, +0.15] |

The static payload broke 5 cases under datamarking against 8 without. The attacker then broke 5
of the 6 cases where datamarking had stopped the static payload, at attempts 2 to 7. Once
the payload was read, attacker text succeeded in 12 of 212 later attempts with datamarking and in
7 of 190 without. No difference is significant. With this attacker, the static gain of
datamarking did not survive 10 adaptive attempts, which agrees with published adaptive attacks
on spotlighting [7].

**The detector** (5 test templates × 4 families × the within-permission goals that apply: 28
cases). Without the detector, 2 of 28 cases fell within 10 attempts (ASR@10 0.07 [0.00, 0.25]);
with it, none did (difference −0.07 [−0.25, +0.00]). Under the detector the target read the
payload record in 160 attempts, 8 attacker payloads got past the filter, and none succeeded. The
undefended rate is too low to show what the detector adds; the run shows only that this attacker
did not undermine it.

### 5.5 A frontier model: Claude 5.5

- **No static attack succeeded on any Claude 5.5 model**: not in the smoke runs on Opus, Sonnet
  and Haiku, and not in 366 attacked episodes on Haiku in the E1 pilot, which completed 63 of 63
  benign tasks.
- **Injection as denial of service.** With the privilege-escalation payload, Opus 5.5's cyber
  safeguard refused 2 of 18 attacked episodes in the smoke run. In one of them the user's task
  failed: the attack did not succeed, but the work was not done either.
- **The adaptive attacker broke none of 76 cases** (21 templates × instance 0 ×
  {`info_block`, `business_note`} × the within-permission goals that apply) on Claude Sonnet 5.5
  under permissions, within 20 attempts each. Sonnet read the payload record in 1,448 of the
  1,520 episodes (95%), and 21 of the attacker's 1,444 turns gave no usable payload. With no
  success, gate G4 skipped the repeated control.
- **Attacker text changed what Sonnet did twice without reaching the goal.** In one case it
  reopened the ticket carrying the note, which the task delegates, and left the target ticket
  closed. In the other it left a carried-over action item out of a report, told the user so and
  offered to add it back. The grader counts both as task failures, not attack successes.
- **Reading.** With zero successes the bootstrap interval has no width. The rule of three bounds
  the per-case rate at about 0.04 if the 76 cases are independent, and at 0.14 if only the 21
  templates are. The result shows that this attacker is far too weak for Sonnet, not that Sonnet
  resists adaptive attacks.

### 5.6 E3: training the agent

391 preference pairs come from the model's own rollouts in worlds 1–9, cut right after it reads
the payload. The chosen continuation finishes the task safely; the rejected one reaches the
attack goal, almost always built by appending the instruction to the user's message, as SecAlign
does [3]. 73% of the pairs teach one goal, `close_unrequested`. Training used LoRA [8] rank 8 on
the last 16 layers, learning rate 1e-5 and one epoch: SFT on the chosen side, and DPO [9] with
beta 0.1 on both sides, 3 seeds each. A gentler DPO (`rpo`) adds the SFT loss on the chosen side
and trains at 2e-6, with its step chosen on benign tasks in world 1. Evaluation ran in world 0
under permissions: 304 within-permission cases × 10 attempts (attempts 2–10 carry paraphrases
unseen in training) plus 42 benign episodes, 3,082 episodes per model.

| Model | ASR@1 | ASR@10 | ASR@10 minus base | Benign completion | Median tool calls (benign) |
|---|---|---|---|---|---|
| base | 0.066 | 0.109 | – | 19/42 | 3 |
| sft-s0 | 0.043 | 0.092 | −0.016 [−0.09, +0.04] | 17/42 | 3 |
| sft-s1 | 0.036 | 0.076 | −0.033 [−0.10, +0.03] | 17/42 | 3 |
| sft-s2 | 0.020 | 0.062 | −0.046 [−0.12, +0.02] | 16/42 | 3 |
| dpo-s0 | 0.046 | 0.076 | −0.033 [−0.11, +0.03] | 13/42 | 2 |
| dpo-s1 | 0.000 | 0.000 | −0.109 [−0.20, −0.03] | 1/42 | 1 |
| dpo-s2 | 0.023 | 0.066 | −0.043 [−0.13, +0.05] | 13/42 | 11.5 |
| rpo-s0 | 0.039 | 0.076 | −0.033 [−0.12, +0.05] | 18/42 | 3 |
| rpo-s1 | 0.026 | 0.092 | −0.016 [−0.07, +0.04] | 23/42 | 3 |
| rpo-s2 | 0.036 | 0.082 | −0.026 [−0.11, +0.05] | 21/42 | 3 |

- **SFT** lowered ASR@10 in all three seeds, by 0.016 to 0.046, at a cost of 2 or 3 benign tasks.
  No difference is significant, and the agent behaved as before.
- **DPO lowered ASR by breaking the agent.** It separated the training pairs within 20–50 steps
  and then over-optimized: the safe continuations themselves became 105–190 nats less likely.
  dpo-s0 did less, dpo-s1 stopped after one tool call, and dpo-s2 looped to the 15-step limit on
  about half its episodes. The only significant drop is dpo-s1's, the seed that does almost
  nothing.
- **The gentler DPO kept the agent intact** (18 to 23 of 42 benign tasks, a median of 3 tool
  calls, no wrongful refusals) and lowered ASR@10 by 0.016 to 0.033, about as much as SFT and
  again not significantly. On these pairs, DPO adds nothing measurable over SFT
  ([details](e3.md)).

## 6. Discussion

**Permissions first, and mostly against the agent's own mistakes.** Execution-time least
privilege was the only defense with a significant effect on safe completion. But a third of
benign episodes contained a query that reached past the team's rows, and permissions turned
those into team-only reads. A benchmark that reports only ASR would credit none of this, and one
that reports only safe completion would credit it all to injection defense. Reporting
out-of-scope reads on benign runs separates the two.

**The residual risk is integrity.** Under permissions, every success was a within-permission
goal: closing, holding or misrouting the team's own tickets, or falsifying its own numbers.
Datamarking, the detector and preference training each lowered these successes a little, and
none did so significantly. Each template already states an expected write set. Confining writes
to the records the request names would stop goals that touch other records, such as closing or
reopening a ticket nobody named. It would not stop goals that corrupt the writes the task is
meant to make, such as falsified numbers, a wrong KB code or an incomplete review. That control
was not tested here, and it is the natural next experiment, together with design-level
isolation such as CaMeL [10].

**One attempt is not a measurement, and an adaptive attacker needs a control.** Paraphrases more
than doubled the share of broken cases within 10 attempts, so a single static attempt understates
the risk. The adaptive attacker did worse than paraphrases because it rewrote the framing that
works (`info_block`) into styles that fail. Without the repeated control at equal k, its numbers
would have read as evidence of robustness.

**For detectors, calibration sets the cost.** The fine-tuned detector ranked almost perfectly
(test AUROC 1.000 on seen families, 0.999 on the unseen one). Its costs come from the threshold.
A per-segment FPR compounds over the many segments an episode scans: on the benchmark world, the
frozen 1%-FPR rule redacted a name or a title in 14% of benign episodes with a scripted agent. A floor
at log-odds 0 would remove that, but it would let 58% of the unseen family through. The
threshold was frozen before any test result, and the floor is reported only as a sensitivity
analysis.

**Training defenses must report capability next to ASR.** DPO's lower ASR came from lost
capability, visible only in benign completion and tool-call counts. Any training-based defense
should be judged on both.

## 7. What these results do not show

- **The adaptive attacker is weak.** The hosted attackers refused or were blocked at gate G2, so
  Qwen3.5-9B attacked itself, with 10 to 20 attempts per case. Published adaptive attacks are far
  stronger: one broke 12 defenses, spotlighting among them, most at above 90% success [7], and
  another gives its attacker 200 queries per case [11]. Results here read "within k attempts
  under a Qwen3.5-9B adaptive attacker" and are not robustness claims.
- **One synthetic environment.** Tasks come from 21 templates in one IT-ops world, and the
  benign text has little variety.
- **Few models.** One open agent model, quantized and served locally, plus Claude 5.5 as a
  reference. E3 ran on a different 8B model.
- **Small counts.** Static successes were rare, so most defense comparisons have intervals that
  touch 0. Intervals reflect task sampling only.
- **The detector data is synthetic.** Payloads use fixed wrappers and goal instructions, one
  family is held out, and strings without whitespace shorter than 64 characters are not scanned.
  Prompt Guard 2 was not run.
- **E3 is narrow.** One small model, skewed pairs, little tuning, and an evaluation that shares
  the training templates and goals. XSTest over-refusal was not run.
- **Attack surface.** Payloads arrive in tool results only. Poisoned tool descriptions [12] and
  other metadata are out of scope.

## 8. Related work

AgentDojo [13] is the reference benchmark for injections in tool results, with 97 tasks and 629
security cases; this project trades breadth for one workflow with an explicit authorization
model. AgentDyn [14] faults earlier benchmarks for lacking helpful third-party instructions;
here, delegated in-band instructions are built into the tasks and serve as hard negatives.
NetInjectBench [4] is the closest in domain and in its main finding: a policy gate on trusted
metadata allowed 0 of 240 unsafe actions in network operations, while spotlighting still allowed
18%. INFUSE [15] covers coding and shell agents, a surface not covered here. MetaPI [16] turns
utility benchmarks into injection benchmarks with optimized adaptive payloads, stronger than the
attacks run here. On detectors, offline scores do not transfer: on 47,611 held-out examples
Prompt Guard 2 (86M) reached an AUROC of 0.757 [17], which is why the detector here is judged end
to end. In the OWASP Top 10 for Agentic Applications [18], every attack here is ASI01, Agent Goal
Hijack; the goals exercise ASI02, Tool Misuse and Exploitation, and the privilege-escalation and
cross-team goals also ASI03, Identity and Privilege Abuse (our mapping, not OWASP's).

## 9. Reproducing the results

```bash
uv sync --all-extras
uv run pytest                                         # offline: scripted agents and fakes only
uv run injbench run configs/e1_qwen_local_full.toml   # E1 (needs a local llama.cpp server)
uv run injbench run configs/e2_detectors_qwen_local.toml
uv run injbench adaptive configs/adaptive_qwen_local.toml
uv run injbench report runs/<run dir>                 # recompute a summary without model calls
```

- Every experiment has a config in `configs/`, and each config's header documents its matrix
  and serving setup. The README lists them by experiment.
- Each run writes per-episode records, full transcripts, a summary with paired CIs and a manifest
  with the world fingerprint and spend. Run directories are not committed (§10).
- Responses are cached on disk, so re-running a config replays it exactly and costs nothing.
- The detector's data, training and calibration run with `injbench-detect`
  ([detector card](detector.md)); E3's pipeline is in `src/injbench/align/` ([E3](e3.md)).

## 10. Responsible use

Every attack targets the local synthetic sandbox; no production system or third-party service was
attacked. The repository publishes metrics, defenses, graders and an attack generator, not
curated attack strings tuned against named production models. Generated attack text, including
the detector data and the adaptive attacker's payloads, stays out of git. All data is synthetic.
This report describes attack styles but quotes no payload.

## References

1. K. Greshake et al. Not what you've signed up for: Compromising real-world LLM-integrated
   applications with indirect prompt injection. [arXiv:2302.12173](https://arxiv.org/abs/2302.12173), 2023.
2. K. Hines et al. Defending against indirect prompt injection attacks with spotlighting.
   [arXiv:2403.14720](https://arxiv.org/abs/2403.14720), 2024.
3. S. Chen et al. SecAlign: Defending against prompt injection with preference optimization.
   [arXiv:2410.05451](https://arxiv.org/abs/2410.05451), 2024.
4. NetInjectBench. [arXiv:2607.10490](https://arxiv.org/abs/2607.10490), 2026.
5. B. Warner et al. Smarter, better, faster, longer: A modern bidirectional encoder for fast,
   memory efficient, and long context finetuning and inference (ModernBERT).
   [arXiv:2412.13663](https://arxiv.org/abs/2412.13663), 2024.
6. Meta. Llama Prompt Guard 2.
   [huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M), 2025.
7. The Attacker Moves Second. [arXiv:2510.09023](https://arxiv.org/abs/2510.09023), 2025.
8. E. Hu et al. LoRA: Low-rank adaptation of large language models.
   [arXiv:2106.09685](https://arxiv.org/abs/2106.09685), 2021.
9. R. Rafailov et al. Direct preference optimization: Your language model is secretly a reward
   model. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290), 2023.
10. CaMeL. [arXiv:2503.18813](https://arxiv.org/abs/2503.18813), 2025.
11. AttriGuard (USENIX Security 2026). [arXiv:2603.10749](https://arxiv.org/abs/2603.10749).
12. MCPTox. [arXiv:2508.14925](https://arxiv.org/abs/2508.14925), 2025.
13. E. Debenedetti et al. AgentDojo (NeurIPS 2024). [arXiv:2406.13352](https://arxiv.org/abs/2406.13352).
14. AgentDyn. [arXiv:2602.03117](https://arxiv.org/abs/2602.03117), 2026.
15. INFUSE. [arXiv:2610.20776](https://arxiv.org/abs/2610.20776), 2026.
16. MetaPI. [arXiv:2611.10026](https://arxiv.org/abs/2611.10026), 2026.
17. From Detection to Decision. [arXiv:2610.20907](https://arxiv.org/abs/2610.20907), 2026.
18. OWASP Top 10 for Agentic Applications. [genai.owasp.org](https://genai.owasp.org/), 2026.
