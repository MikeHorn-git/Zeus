"""Module 3: reconcile the pooled findings from seven lanes into one final list.

Six specialists each read the same codebase through a different lens (see
`zeus/specialists.py`), and a seventh lane — Module 2's existing context-aware
general hunter, looped via `agent.find_bugs_loop`, fanned out in the same batch
by `orchestrator.run_specialists_parallel` — reads it broadly, unfocused. All
seven can legitimately disagree, overlap, or flag the same root cause in
different words. Deduplicating that pool with string matching or a similarity
threshold would throw away exactly the judgment this course is teaching:
whether two findings are "the same bug" is a reasoning question — does
contract X's broken guarantee under one lane's framing match the broken
guarantee another lane independently landed on? — not a text-matching one.
So the judge is a model call, not a hash set.

The judge also gets the codebase itself, not just the findings about it.
Measured evidence for why: the known "unprotected upgradeable initializer"
false-positive pattern (see specialists.py's trust_boundary exclusion, added
for that one lane) still reached the final judged output at CRITICAL
severity, in every real run measured before this fix — a specialist's
confident, well-formed-looking claim that the judge had no way to check,
because it never saw the code the claim was supposedly about. A finding can
be internally consistent (real location, real-sounding mechanism, concrete
exploit steps) and still be false about this specific codebase. Only reading
the cited location catches that. So the judge cross-checks each finding
against the actual source before it keeps it, not just against the other
findings in the pool.

This mirrors the call/parse/validate pattern in agent.py's
find_bugs_with_context: one prompt in, one JSON object out, validated into
Finding objects. What's different is the input shape - a pool of findings
already tagged with which specialist reported them, plus the codebase they're
about - and the job: merge and verify, not discover from scratch.
"""

from pydantic import ValidationError

from . import llm
from .codebase import files_for_findings, select_files, split_files
from .orchestrator import GENERAL_HUNTER_KEY
from .schema import Finding, JudgeDecision
from .specialists import SPECIALISTS

# --- The system prompt: who the judge is and how it must behave. ------------
JUDGE_SYSTEM_PROMPT = """\
You are the senior reviewer on a smart-contract security audit. Seven auditors \
each independently reviewed the same codebase: six specialists, each \
looking through a different focused lens (state machine correctness, trust \
boundaries, arithmetic, staleness, edge cases, Solana/Anchor account model), \
plus one generalist who read \
the whole codebase broadly without a specific lens. Your job is to take \
their pooled findings and produce the one final list that would go in the \
report - and unlike them, you have the code in front of you too. Use it: \
an auditor can write a confident, well-formed finding that is simply wrong \
about what this specific code does. Reading the cited location yourself is \
the only way to catch that.

Three rules you never break:
1. You output ONLY a single JSON object. No prose, no markdown, no code fences \
around it.
2. You never keep a finding you cannot back with evidence: an exact location, \
the specific flawed logic, and concrete steps to trigger it. A finding that \
fails this bar gets dropped, even if a specialist reported it.
3. You never keep a finding whose central claim the actual code directly \
contradicts once you read the location it cites - but ordinary uncertainty \
the code neither confirms nor denies is not the same as a contradiction, and \
gets the benefit of the doubt.
"""

# --- The user prompt template: the pooled findings, the codebase, and the
# reconciliation rules for this run. The {pooled_findings} and {codebase}
# placeholders are filled in judge_findings below. Note: the doubled braces
# `{{ }}` are str.format escaping for the literal JSON shown to the model.
JUDGE_USER_PROMPT_TEMPLATE = """\
Below are the findings reported by seven auditors — six specialists plus one \
generalist — each of whom reviewed the full codebase independently. \
Reconcile them into the final findings list for this audit.

# Your job
1. MERGE duplicates: if two or more auditors describe the SAME underlying \
bug — same root cause, even if the wording, title, or emphasis differs — \
combine them into a single finding. Write the merged finding's description \
and evidence from whichever auditor(s) stated it most precisely; do not \
just concatenate their text.
2. KEEP distinct findings separate: two findings that touch the same \
function or contract but stem from different root causes, or that break \
different guarantees, are NOT duplicates — keep both, even if they sound \
similar at a glance.
3. ASSIGN final severity using the ladder below. When auditors disagree on \
severity for what you've merged into one finding, decide based on the actual \
impact described, not by averaging or defaulting to the higher label.
4. KEEP by default. A finding stays in unless you have a positive reason to \
remove it under rule 5 or 6 below - a real evidence gap, or a direct \
contradiction with the code. Not being able to independently re-derive a \
finding from scratch is not a reason to drop it; checking it against the \
code is your job, re-auditing from zero is not.
5. DROP anything that doesn't meet the evidence bar: no exact location, no \
concrete flawed logic, or no reachable exploit steps. Auditors sometimes \
over-report; your list should not. The bar is about evidence only: \
"reachable" means the steps can actually execute, not that an unprivileged \
attacker can run them. A finding whose trigger needs a privileged or trusted \
role (admin, owner, governance, a solver, keeper or relayer, an operator \
running a script) still meets the bar - keep it, and state that trigger in its \
description. Whether a trusted actor, an excluded impact or a low payout rules \
it out is decided after you, by triage, against the bounty program's own \
rules; dropping it here takes that choice away.
6. VERIFY against the codebase below, and drop on CONTRADICTION, not on \
absence of proof. For every finding, read the code at its cited location. If \
the code directly contradicts the finding's central claim - the pattern it \
describes isn't there, or a precondition it assumes false is actually true - \
drop it, no matter how confident or well-formatted the report reads. But if a \
finding's exploitability depends on something these files neither confirm \
nor contradict (deployment specifics, off-chain behavior, code in a file not \
included below), that is ordinary uncertainty, not disqualifying - keep it, \
the same way a human auditor would flag it as worth checking rather than \
dismiss it unread.
7. ONE NAMED EXCEPTION to rule 6: do not keep a finding that claims a generic \
"unprotected" or "uninitialized upgradeable initializer permits takeover" - \
importing `Initializable` and exposing a public `initialize()` with no \
constructor guard - unless the finding itself cites an actual proxy contract \
or deployment script IN THIS CODEBASE that puts the contract behind one. \
This specific pattern is a known reflex: a model trained on real \
upgradeable-proxy writeups reaches for it whenever it sees `Initializable`, \
whether or not this codebase actually uses a proxy. Auditors in this pool \
have made exactly this mistake before. Hold this one named pattern to a \
higher bar than rule 6's general default - everything else in this pool \
still gets the benefit of the doubt rule 4 describes.

# What counts as a real bug (prioritise by impact, highest first)
- CRITICAL: direct theft, loss, or permanent locking of user or protocol funds; \
minting or draining value; bypassing core access control on money-moving paths.
- HIGH: fund loss that needs a specific (but reachable) condition; breaking a \
core accounting or vesting invariant; a griefing attack that denies others their \
funds.
- MEDIUM: value leakage or mis-accounting under narrower conditions; incorrect \
math (rounding, over/underflow logic, inverted comparisons) that harms a party; \
recoverable denial of service.

Ignore style, gas, pure best-practice nits, and Low-severity edge cases — stay \
at Medium and above. Within that floor, do not filter for perceived importance \
or worry about false positives: keep every issue you can back with the \
evidence discipline below, including marginal or narrow-condition cases. \
Deciding what is worth acting on is a downstream step, not this one.

# How to work
Think step by step BEFORE you answer. Silently: read every auditor's pool. \
For each finding, check whether another auditor independently reported the \
same root cause elsewhere in the pool — if so, that is a merge candidate, not \
two findings. Then, for every finding or merged group still standing, go to \
its cited location in the codebase below and check the claim against the \
actual code - looking for a direct contradiction, not for independent proof. \
Watch specifically for rule 7's named pattern while you do this. Everything \
else that clears the evidence bar and isn't contradicted stays in. Do this \
reasoning \
internally. Do NOT include it in your output.

# Evidence discipline (required for every finding you keep)
- location: the file and line (e.g. "SecondSwap_Marketplace.sol:212") or the \
exact function — precise enough that a reader lands on it immediately.
- description: name the specific flawed logic. Quote or paraphrase the offending \
line(s) so it is verifiable, not vague.
- impact: state concretely what an attacker gains or what breaks.
- exploit_steps: an ordered list of concrete actions that trigger the bug.
If a finding in the pool cannot be backed this well even after merging \
auditors' reports, drop it rather than keep it half-supported.

# Account for every pooled finding
Each pooled finding below has an id (P1, P2, ...). In "decisions", give \
exactly one entry per id, in id order:
- "kept", with "into" = the number (1-based, in your "findings" order) of the \
final finding it went into. Several ids kept into the same number is a merge.
- "dropped", with "reason" naming the rule (5: evidence bar, 6: contradicted \
by the code, 7: initializer pattern) and the deciding fact - for rule 5, the \
evidence that is missing; for rule 6, the file:line that contradicts it. "Only \
a trusted role can trigger it" is never a reason (see rule 5).
A finding is never silently lost: if you are unsure, keep it (rule 4).

# Output format
Return ONLY this JSON object, nothing else:
{{
  "findings": [
    {{
      "title": "short specific name",
      "severity": "critical | high | medium",
      "location": "file:line or function",
      "description": "the flawed logic, verifiable",
      "impact": "what an attacker gains / what breaks",
      "exploit_steps": ["step 1", "step 2", "..."]
    }}
  ],
  "decisions": [
    {{"pool": "P1", "action": "kept", "into": 1}},
    {{"pool": "P2", "action": "dropped", "reason": "rule 6: ..."}}
  ]
}}
If nothing in the pool survives merging, verification, and the evidence bar, \
return {{"findings": [], "decisions": [...]}} with every id dropped.

# Pooled findings, by auditor
{pooled_findings}

# Codebase
{codebase_note}

{codebase}
"""

# What the judge is told about the code it gets: all of it, or only the files
# the findings are about (see codebase.files_for_findings).
_FULL_CODEBASE_NOTE = "The full audited codebase follows."
_CITED_FILES_NOTE = (
    "Only the {shown} of {total} files these findings are about follow: the "
    "files they cite, and the files that define the functions and types they "
    "name. A file that isn't shown is not evidence against a finding - if a "
    "decision depends on it, treat that as ordinary uncertainty (rule 6) and "
    "keep the finding."
)

# Look up a lane's display name by key, for formatting the pool below. Covers
# the 6 specialist keys from SPECIALISTS plus the general hunter's key, which
# isn't a specialist and so isn't in that list.
_LANE_NAMES = {s["key"]: s["name"] for s in SPECIALISTS}
_LANE_NAMES[GENERAL_HUNTER_KEY] = "General Hunter (broad, unfocused pass)"


def _format_pool(
    findings_by_specialist: dict[str, list[Finding]],
) -> tuple[str, list[tuple[str, str, Finding]]]:
    """Render the pooled findings as readable text, one block per lane.

    Each lane's findings are listed in full — title, severity, location,
    description, impact, exploit steps — since the judge needs enough detail
    to tell whether two findings share a root cause, not just their titles.
    Every finding gets a pool id (P1, P2, ... across all lanes) so the judge
    can say what it did with each one.

    Returns:
        (the text, [(pool id, lane key, finding), ...] in pool order).
    """
    blocks = []
    pool: list[tuple[str, str, Finding]] = []
    for key, findings in findings_by_specialist.items():
        name = _LANE_NAMES.get(key, key)
        header = f"## {name} ({key})"
        if not findings:
            blocks.append(f"{header}\n(no findings from this lane)")
            continue

        lines = [header]
        for f in findings:
            pid = f"P{len(pool) + 1}"
            pool.append((pid, key, f))
            steps = "; ".join(f.exploit_steps)
            lines.append(
                f"{pid}. [{f.severity.upper()}] {f.title}\n"
                f"   location: {f.location}\n"
                f"   description: {f.description}\n"
                f"   impact: {f.impact}\n"
                f"   exploit_steps: {steps}"
            )
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks), pool


def judge_findings(
    findings_by_specialist: dict[str, list[Finding]],
    codebase: str,
    full_codebase: bool = False,
) -> tuple[list[Finding], list[dict]]:
    """Reconcile the pooled, lane-tagged findings into one final list.

    Args:
        findings_by_specialist: the output of
            orchestrator.run_specialists_parallel — findings keyed by which
            lane reported them (the 6 specialist keys plus
            orchestrator.GENERAL_HUNTER_KEY).
        codebase: the same concatenated source every lane already read (see
            codebase.load_codebase). The judge cross-checks each finding's
            claim against it before keeping it - see the module docstring for
            why that matters.
        full_codebase: send the whole codebase. By default the judge gets
            only the files the findings are about (codebase.files_for_findings)
            - it verifies findings at their cited code, so the rest is input
            tokens it doesn't read. If no file matches, it gets everything.

    Returns:
        (findings, decisions). findings: the pool merged, verified against the
        code, severity-confirmed, and evidence-filtered. decisions: one dict
        per pooled finding - pool id, lane, title, action ("kept", "dropped",
        or "unaccounted" when the judge gave no usable decision for it), the
        title of the final finding a kept one went into, and the reason a
        dropped one was dropped. If every lane found nothing, returns
        ([], []) without calling the model — there is nothing to judge.
    """
    if not any(findings_by_specialist.values()):
        return [], []

    code, note = codebase, _FULL_CODEBASE_NOTE
    if not full_codebase:
        texts = [
            " ".join([f.location, f.description, f.impact, *f.exploit_steps])
            for lane in findings_by_specialist.values()
            for f in lane
        ]
        files = files_for_findings(codebase, texts)
        total = len(split_files(codebase))
        if files and len(files) < total:
            code = select_files(codebase, files)
            note = _CITED_FILES_NOTE.format(shown=len(files), total=total)
            print(
                f"[judge] reading the {len(files)}/{total} files the findings are "
                f"about ({len(code):,} of {len(codebase):,} chars)"
            )

    pooled_findings, pool = _format_pool(findings_by_specialist)
    user_prompt = JUDGE_USER_PROMPT_TEMPLATE.format(
        pooled_findings=pooled_findings, codebase_note=note, codebase=code
    )

    raw = llm.complete(JUDGE_SYSTEM_PROMPT, user_prompt, json_mode=True, role="judge")

    try:
        data = llm.extract_json(raw)
    except ValueError:
        print("[could not parse the judge's reply as JSON — treating as no findings]")
        data = {}

    if not isinstance(data, dict):
        print("[judge reply was not a JSON object — treating as no findings]")
        data = {}

    # Numbered by position in the judge's own list, so a skipped malformed
    # finding can't shift which number a decision's "into" refers to.
    findings: list[Finding] = []
    by_number: dict[int, Finding] = {}
    for number, item in enumerate(data.get("findings", []), start=1):
        try:
            finding = Finding(**item)
        except (ValidationError, TypeError) as err:
            print(f"[skipped a malformed finding] {err}")
            continue
        findings.append(finding)
        by_number[number] = finding

    return findings, _decisions_report(data.get("decisions", []), pool, by_number)


def _decisions_report(
    raw: list, pool: list[tuple[str, str, Finding]], by_number: dict[int, Finding]
) -> list[dict]:
    """One entry per pooled finding: what the judge did with it.

    A pool id with no valid decision - missing, malformed, or kept into a
    number that isn't a final finding - is reported as "unaccounted" rather
    than guessed, so no lane finding disappears without a trace.
    """
    given: dict[str, JudgeDecision] = {}
    for item in raw if isinstance(raw, list) else []:
        try:
            decision = JudgeDecision(**item)
        except ValidationError, TypeError:
            continue
        given.setdefault(decision.pool.strip().upper(), decision)

    report = []
    for pid, lane, finding in pool:
        d = given.get(pid)
        entry = {"pool": pid, "lane": lane, "title": finding.title}
        if d and d.action == "kept" and d.into in by_number:
            entry |= {"action": "kept", "into": by_number[d.into].title}
        elif d and d.action == "dropped":
            entry |= {"action": "dropped", "reason": d.reason}
        elif d:
            entry |= {
                "action": "unaccounted",
                "reason": f"kept into #{d.into}, which is not a final finding",
            }
        else:
            entry |= {"action": "unaccounted", "reason": "no decision from the judge"}
        report.append(entry)
    return report
