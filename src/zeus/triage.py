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

The model does not decide REPORT/DROP. It reports facts about each finding
(TriageFacts: who triggers it, what it achieves, any doc comment saying it is
deliberate, and with --scope the matching listed impact or exclusion), each
citing file:line. Zeus then checks every quote - an "intended" quote must be
in the codebase, a listed impact or exclusion in the program rules; one that
isn't is ignored - and derives the verdict with RULES below: an ordered list
of plain data, first match wins, each verdict naming its rule. The same facts
always give the same verdict, and a DROP always traces back to one rule.

Program rules come from the bounty program that --scope looks up for the
target (see scope.py), rendered by scope.build_rules. With them, an asset
outside scope, a verified exclusion, or a missing listed impact drops the
finding, and a listed impact sets the severity instead of RULES' caps.

The prompt is built the way specialists.py builds its lenses: shared blocks
assembled by _build_user_prompt_template.
"""

import json
import re

from pydantic import ValidationError

from . import llm
from .schema import Finding, TriageFacts, TriageVerdict

TRIAGE_SYSTEM_PROMPT = """\
You are a bug bounty triager for smart-contract programs (Immunefi and \
Code4rena style). Every finding you receive has already been verified as real \
by a reviewer who read the code. Your job is different: establish the facts \
a bounty program decides on - who can trigger it, what it achieves, whether \
the code documents it as deliberate, and how the program's own rules classify \
it. You have the full codebase - use it to check every fact.

Two rules you never break:
1. You output ONLY a single JSON object. No prose, no markdown, no code fences \
around it.
2. Every fact cites the file:line that shows it (the access check, the doc \
comment, the absence of any reader), and every quote is copied exactly. A \
fact you cannot anchor in the code is not a fact.
"""

# --- Shared blocks, assembled by _build_user_prompt_template below. ---------
_QUESTIONS = """\
# The facts to establish, per finding
1. trigger - who can trigger it? Find the actual access checks on the path \
(put the file:line in "trigger_check"), then pick one:
   - "anyone": an unprivileged actor, or any user of the protocol;
   - "outside_role": a role the protocol hands to outside parties (token \
issuers, listing sellers, vault or pool creators, registered partners). They \
are not trusted;
   - "operator_routine": the trusted operator (admin, owner, governance, a \
fixed key) doing a routine, legitimate action - changing a fee, rotating or \
migrating an address, toggling a flag - that has a harmful side effect it \
would not intend;
   - "operator_malicious": the operator acting maliciously, a compromised key, \
or the operator setting a parameter to an absurd value. Only when the harm \
needs the operator itself to act against users: if the operator merely does \
its normal setup (registering an issuer, adding a token, opening a market) \
and someone else then exploits it, classify by who exploits it.
2. impact - what does it actually achieve? One of "theft", \
"permanent_lock", "temporary_freeze", "wrong_accounting", "griefing", \
"none"; and "impact_severity", the severity that confirmed impact deserves. \
Search the whole codebase before claiming in-protocol impact: if the affected \
state (an oracle, a counter, a flag) is written but never read by the program \
itself, set "outside_only" to true.
3. intended_quote - does a doc comment or comment in the code say that the \
exact behavior the finding reports, including the consequence it complains \
about, is deliberate? If so, copy that text exactly (at least a few words); \
otherwise leave it empty. A comment that only describes what the function \
does, its units or its parameters is not it. Your own sense that something \
"looks like a design choice" is not a quote - leave it empty.\
"""

# {rules} is a real str.format placeholder: scope.build_rules(scope) for the
# program given with --scope, or _NO_RULES.
_PROGRAM_RULES = """\
# Program rules
When program rules are given below - often a bounty program's scope page - \
also establish:
4. in_scope - if they list in-scope assets, is the finding's code in one of \
them (true or false)? Leave it null if no assets are listed.
5. listed_impact - if they list impacts per severity, copy exactly the listed \
impact that matches what the finding actually achieves, and its severity in \
"listed_severity". Leave both empty if none matches.
6. exclusion - if they exclude a class of issue that covers this finding (for \
example attacks that need privileged access), copy that exclusion exactly. \
Prohibited activities are not exclusions: a list of activities the program \
prohibits ("Any denial of service attacks", "testing on mainnet", \
"phishing") restricts how researchers may TEST; it never excludes bugs of \
that kind.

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
      "trigger": "anyone | outside_role | operator_routine | operator_malicious",
      "trigger_check": "file:line of the access check",
      "impact": "theft | permanent_lock | temporary_freeze | wrong_accounting | griefing | none",
      "impact_severity": "critical | high | medium | low | informational",
      "outside_only": false,
      "intended_quote": "",
      "in_scope": null,
      "listed_impact": "",
      "listed_severity": null,
      "exclusion": "",
      "reason": "the deciding facts, citing file:line"
    }}
  ]
}}\
"""

_NO_RULES = "None given - apply the default rules."


def _build_user_prompt_template(intro: str) -> str:
    """Assemble the triage user prompt from the shared blocks.

    Same pattern as specialists._build_user_prompt_template: the blocks stay
    fixed, the arguments are the parts that could vary.

    Args:
        intro: the opening line naming the job.

    Returns:
        A str.format template with `{rules}`, `{findings}` and `{codebase}`
        placeholders.
    """
    return f"""\
{intro}

{_QUESTIONS}

{_PROGRAM_RULES}

{_OUTPUT_FORMAT}

# Findings
{{findings}}

# Codebase
{{codebase}}
"""


TRIAGE_USER_PROMPT_TEMPLATE = _build_user_prompt_template(
    intro="Triage the findings below. For each one, establish the facts by "
    "reading the codebase. Report facts only - the verdict is derived from them."
)


def _format_findings(findings: list[Finding]) -> str:
    """Number the findings 1..N as JSON blocks, so verdicts can name them."""
    return "\n\n".join(
        f"## Finding {i}\n{json.dumps(f.model_dump(), indent=2)}"
        for i, f in enumerate(findings, start=1)
    )


# --- From facts to a verdict -------------------------------------------------
# The rules, in order; the first whose "if" matches the facts decides. A rule
# either DROPs the finding or caps its severity ("cap"); without a matching
# cap the severity is the one the impact deserves. Conditions are fact values
# (a list means any of them). "intended": True matches only a quote verified in
# the codebase. To try other rules, add a list and point DEFAULT_RULES at it.
RULES: dict[str, list[dict]] = {
    "bounty": [
        {
            "name": "operator-malicious",
            "if": {"trigger": "operator_malicious"},
            "drop": "needs a malicious or compromised operator, or an absurd "
            "parameter value",
        },
        {"name": "no-impact", "if": {"impact": "none"}, "drop": "no impact"},
        {
            # A cap, not a drop: a comment can describe a behavior without
            # making its consequence acceptable, so it never hides a finding.
            "name": "documented-intended",
            "if": {"intended": True},
            "cap": "low",
            "why": "documented in the code as intended",
        },
        {
            "name": "outside-consumers-only",
            "if": {"outside_only": True},
            "cap": "low",
            "why": "only outside consumers are affected",
        },
        {
            "name": "operator-routine",
            "if": {"trigger": "operator_routine"},
            "cap": "medium",
            "why": "a routine operator action with an unintended side effect",
        },
    ],
}
DEFAULT_RULES = "bounty"

_SEVERITY_ORDER = ["informational", "low", "medium", "high", "critical"]

# Quotes shorter than this many words prove nothing ("by design").
_MIN_QUOTE_WORDS = 4


def _normalize(text: str) -> str:
    """Text reduced to its words, for checking that a quote is in a source.

    Drops the codebase's `N:` / `N:+` line prefixes and comment markers, and
    collapses whitespace and case, so a quote spanning lines still matches.
    """
    text = re.sub(r"(?m)^\s*\d+:\+?\s?", " ", text)
    text = re.sub(r"/\*+|\*+/|^\s*\*|///?|#", " ", text, flags=re.MULTILINE)
    return " ".join(re.findall(r"[\w'%.$-]+", text.lower()))


def _quoted_in(quote: str, source_normalized: str) -> bool:
    """Is `quote` (long enough to mean something) a verbatim part of the source?"""
    q = _normalize(quote)
    return len(q.split()) >= _MIN_QUOTE_WORDS and q in source_normalized


def _matches(condition: dict, facts: dict) -> bool:
    for key, want in condition.items():
        have = facts.get(key)
        if isinstance(want, list) and have not in want:
            return False
        if not isinstance(want, list) and have != want:
            return False
    return True


def _rank(severity: str) -> int:
    return _SEVERITY_ORDER.index(severity)


def derive_verdict(
    finding: Finding,
    facts: TriageFacts,
    codebase_normalized: str,
    rules_text: str | None,
    rule_set: str = DEFAULT_RULES,
) -> TriageVerdict:
    """Turn one finding's facts into a verdict, checking every quote.

    Args:
        finding: the judged finding (its severity is the claimed one).
        facts: what the model reported.
        codebase_normalized: _normalize of the codebase triage read.
        rules_text: the program rules, or None.
        rule_set: the RULES list to apply.

    Returns:
        The verdict: DROP, or REPORT / DOWNGRADE at the derived severity
        (DOWNGRADE when it is below the finding's claimed severity, or below
        medium). `facts` in it has unverified quotes cleared.
    """
    data = facts.model_dump()
    if not _quoted_in(facts.intended_quote, codebase_normalized):
        data["intended_quote"] = ""
    rules_normalized = _normalize(rules_text) if rules_text else ""
    for key in ("listed_impact", "exclusion"):
        if not (rules_normalized and _quoted_in(data[key], rules_normalized)):
            data[key] = ""
    matched = dict(data, intended=bool(data["intended_quote"]))
    trigger = facts.trigger.replace("_", " ")
    if facts.trigger_check:
        trigger += f" ({facts.trigger_check})"

    def verdict(kind: str, severity: str, rule: str, why: str) -> TriageVerdict:
        reason = why + (f". {facts.reason}" if facts.reason else "")
        return TriageVerdict(
            verdict=kind,
            severity=severity,
            trigger=trigger,
            reason=reason,
            rule=rule,
            facts=data,
        )

    # Program rules first: they decide scope and severity when given.
    if rules_text:
        if data["in_scope"] is False:
            return verdict(
                "DROP",
                "informational",
                "program-asset",
                "outside the program's in-scope assets",
            )
        if data["exclusion"]:
            return verdict(
                "DROP",
                "informational",
                "program-exclusion",
                f'excluded by the program: "{data["exclusion"]}"',
            )
        if "## Impacts in scope" in rules_text and not data["listed_impact"]:
            return verdict(
                "DROP",
                "informational",
                "program-impact",
                "matches no impact the program lists",
            )

    severity, rule, why = (
        facts.impact_severity,
        "impact",
        "severity of the confirmed impact",
    )
    for r in RULES[rule_set]:
        if not _matches(r["if"], matched):
            continue
        if "drop" in r:
            return verdict("DROP", "informational", r["name"], r["drop"])
        if _rank(severity) > _rank(r["cap"]):
            severity, rule = r["cap"], r["name"]
            why = f"capped at {r['cap']}: {r['why']}"
            if r["name"] == "documented-intended":
                why += f' ("{data["intended_quote"]}")'
        break
    if rules_text and data["listed_impact"] and data["listed_severity"]:
        severity, rule = data["listed_severity"], "program-impact"
        why = f'listed impact: "{data["listed_impact"]}"'

    claimed = finding.severity
    kind = (
        "REPORT"
        if _rank(severity) >= max(_rank(claimed), _rank("medium"))
        else "DOWNGRADE"
    )
    return verdict(kind, severity, rule, why)


def triage_findings(
    findings: list[Finding], codebase: str, rules: str | None = None
) -> list[TriageVerdict | None]:
    """Triage judged findings in one call.

    Args:
        findings: the judge's final findings, in the order they will be shown.
        codebase: the same codebase blob the judge read.
        rules: optional program rules (scope.build_rules of the --scope
            program), passed to the model verbatim and used to check its
            quotes of listed impacts and exclusions.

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

    codebase_normalized = _normalize(codebase)
    program_rules = rules.strip() if rules and rules.strip() else None
    for item in data.get("triage", []):
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if not isinstance(index, int) or not 1 <= index <= len(findings):
            print(f"[skipped a triage entry with a bad index: {index!r}]")
            continue
        try:
            facts = TriageFacts(**{k: v for k, v in item.items() if k != "index"})
        except (ValidationError, TypeError) as err:
            print(f"[skipped a malformed triage entry] {err}")
            continue
        verdicts[index - 1] = derive_verdict(
            findings[index - 1], facts, codebase_normalized, program_rules
        )
    return verdicts
