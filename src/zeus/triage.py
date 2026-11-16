"""Triage: decide which judged findings a bug bounty program would pay for.

The judge answers "is this bug real?". Triage answers a different question:
"is it worth reporting?". A finding can be real and still worthless to report,
and measured runs on raydium cp-swap produced only those: a division by zero
that needs an admin to set a 0% fee, a "duplicate pools" bug that a doc comment
documents as intended, and two oracle bugs in an oracle the program never
reads. Triage filters those out before anyone spends time or tokens proving
them (the PoC step comes after it).

It runs as ONE call over all judged findings with the full codebase, the same
shape as the judge. Cited files alone are not enough: "does anything inside
the program read this oracle?" can only be answered by searching everything.

The prompt is built the way specialists.py builds its lenses: shared blocks
(the three questions, the default rules, how to apply program rules, the
output format) assembled by _build_user_prompt_template. Program rules fill
the {rules} slot and override the defaults: in-scope assets, the listed
impact per severity, and exclusions. They come from the bounty program that
--scope looks up for the target (see scope.py), rendered by scope.build_rules.
"""

import json

from pydantic import ValidationError

from . import llm
from .schema import Finding, TriageVerdict

TRIAGE_SYSTEM_PROMPT = """\
You are a bug bounty triager for smart-contract programs (Immunefi and \
Code4rena style). Every finding you receive has already been verified as real \
by a reviewer who read the code. Your job is different: decide whether a \
bounty program would pay for it, and at what severity. You have the full \
codebase - use it to check every fact your decision rests on.

Two rules you never break:
1. You output ONLY a single JSON object. No prose, no markdown, no code fences \
around it.
2. Every reason cites the file:line of the fact that decides it (the access \
check, the doc comment, the absence of any reader). A decision you cannot \
anchor in the code is not a decision.
"""

# --- Shared blocks, assembled by _build_user_prompt_template below. ---------
_QUESTIONS = """\
# The three questions
1. Who can trigger it? Find the actual access checks on the path. If only a \
privileged role (admin, owner, governance, a fixed key) can trigger it - \
including by misconfiguring a parameter - say so.
2. Is it intended? Look for doc comments, comments, or naming that describe \
the behavior as deliberate. Documented behavior is not a bug.
3. Who loses what? Funds stolen or permanently locked from users or the \
protocol rank highest. Search the whole codebase before claiming in-protocol \
impact: if the affected state (an oracle, a counter, a flag) is written but \
never read by the program itself, only outside consumers are affected.\
"""

_DEFAULT_RULES = """\
# Default rules (program rules below override these)
- Privileged-only trigger: DROP, unless an unprivileged actor can reach the same \
outcome.
- Intended or documented behavior: DROP.
- Impact only on outside consumers, with no funds at risk in the protocol: \
DOWNGRADE to low or informational.
- Real, reachable by an unprivileged actor, with the impact the finding \
claims: REPORT at the severity that impact deserves.
- Otherwise DOWNGRADE to the severity the confirmed impact supports.\
"""

# {rules} is a real str.format placeholder: scope.build_rules(scope) for the
# program given with --scope, or _NO_RULES.
_PROGRAM_RULES = """\
# Program rules
When program rules are given below - often a bounty program's scope page - \
they override the default rules above. Apply each part they contain:
1. Assets in scope: if they list in-scope assets (programs, contracts, \
repositories, addresses), DROP any finding in code outside them, and name the \
listed asset you checked in the reason.
2. Impacts in scope: if they list impacts per severity, find the listed impact \
that matches what the finding actually achieves. Quote that impact in the \
reason and use its severity, not your own. If no listed impact matches, DROP \
the finding as out of scope.
3. Exclusions: if they exclude a class of issue (for example attacks that need \
privileged access, or third-party oracle data), DROP findings in that class \
and name the exclusion.
4. Prohibited activities are not exclusions. A list of activities the program \
prohibits ("Any denial of service attacks", "testing on mainnet", "phishing") \
restricts how researchers may TEST; it does not exclude bugs of that kind. \
Never DROP a finding because its class appears in such a list - only an \
exclusion or a missing listed impact can do that.

{rules}\
"""

# Note: the doubled braces `{{ }}` below are str.format escaping for the
# literal JSON we show the model — they render as single braces.
_OUTPUT_FORMAT = """\
# Output format
Return ONLY this JSON object, one entry per finding, using its index:
{{
  "triage": [
    {{
      "index": 1,
      "verdict": "REPORT | DOWNGRADE | DROP",
      "severity": "critical | high | medium | low | informational",
      "trigger": "who can trigger it, e.g. 'any user' or 'admin only'",
      "reason": "the deciding fact, citing file:line (and the listed impact)"
    }}
  ]
}}\
"""

_NO_RULES = "None given - apply the default rules."


def _build_user_prompt_template(intro: str, default_rules: str) -> str:
    """Assemble the triage user prompt from the shared blocks.

    Same pattern as specialists._build_user_prompt_template: the blocks stay
    fixed, the arguments are the parts that could vary.

    Args:
        intro: the opening line naming the job.
        default_rules: the "# Default rules" block, applied when no program
            rules override it.

    Returns:
        A str.format template with `{rules}`, `{findings}` and `{codebase}`
        placeholders.
    """
    return f"""\
{intro}

{_QUESTIONS}

{default_rules}

{_PROGRAM_RULES}

{_OUTPUT_FORMAT}

# Findings
{{findings}}

# Codebase
{{codebase}}
"""


TRIAGE_USER_PROMPT_TEMPLATE = _build_user_prompt_template(
    intro="Triage the findings below. For each one, answer the three questions "
    "by reading the codebase, apply the rules, then give a verdict.",
    default_rules=_DEFAULT_RULES,
)


def _format_findings(findings: list[Finding]) -> str:
    """Number the findings 1..N as JSON blocks, so verdicts can name them."""
    return "\n\n".join(
        f"## Finding {i}\n{json.dumps(f.model_dump(), indent=2)}"
        for i, f in enumerate(findings, start=1)
    )


def triage_findings(
    findings: list[Finding], codebase: str, rules: str | None = None
) -> list[TriageVerdict | None]:
    """Triage judged findings in one call.

    Args:
        findings: the judge's final findings, in the order they will be shown.
        codebase: the same codebase blob the judge read.
        rules: optional program rules (scope.build_rules of the --scope
            program), passed to the model verbatim; they override the default
            rules.

    Returns:
        One entry per finding, aligned with `findings`: its TriageVerdict, or
        None where the model's reply had no usable verdict for it (shown as
        untriaged rather than guessed). An empty `findings` makes no call.

    Raises:
        llm.UsageLimitError: if the usage limit is hit; the caller keeps the
            judged findings and reports them untriaged.
    """
    if not findings:
        return []

    user_prompt = TRIAGE_USER_PROMPT_TEMPLATE.format(
        rules=rules.strip() if rules and rules.strip() else _NO_RULES,
        findings=_format_findings(findings),
        codebase=codebase,
    )
    raw = llm.complete(TRIAGE_SYSTEM_PROMPT, user_prompt, json_mode=True, role="triage")

    verdicts: list[TriageVerdict | None] = [None] * len(findings)
    try:
        data = llm.extract_json(raw)
    except ValueError:
        print("[could not parse triage's reply as JSON — findings left untriaged]")
        return verdicts
    if not isinstance(data, dict):
        print("[triage reply was not a JSON object — findings left untriaged]")
        return verdicts

    for item in data.get("triage", []):
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if not isinstance(index, int) or not 1 <= index <= len(findings):
            print(f"[skipped a triage verdict with a bad index: {index!r}]")
            continue
        try:
            verdicts[index - 1] = TriageVerdict(
                **{k: v for k, v in item.items() if k != "index"}
            )
        except (ValidationError, TypeError) as err:
            print(f"[skipped a malformed triage verdict] {err}")
    return verdicts
