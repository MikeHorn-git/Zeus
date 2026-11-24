"""Chaining: report judged findings that combine into a more severe one.

The judge keeps each finding on its own merits, so two Medium findings that
together cause a High-impact outcome are reported as two Mediums. This pass
reads the judged findings side by side and reports a combination when one
finding's outcome satisfies a precondition of another (a missing check lets
the state reach what a second finding needs), or when issues on the same state
compound - and only when the code shows the link and the combined impact is
strictly more severe than each part.

One call over the judged findings plus the files they are about (the same
selection the judge uses). Each chain comes back as a Finding whose `combines`
lists its components; chains that don't raise severity above every component
are discarded here, so the pass can only add escalations, never noise at the
same level. Chains go on to triage with the other findings.
"""

import json

from pydantic import ValidationError

from . import llm
from .codebase import files_for_findings, select_files
from .schema import Finding

# Severity ladder used to check that a chain is a real escalation.
_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}

CHAIN_SYSTEM_PROMPT = """\
You are the lead reviewer on a smart-contract security audit, writing the \
final report. The findings you receive have each been verified against the \
code. Your job is narrow: find combinations of them that the report must \
describe together because, combined, their impact is more severe than any of \
them alone.

Two rules you never break:
1. You output ONLY a single JSON object. No prose, no markdown, no code fences \
around it.
2. You never report a combination you cannot back with the code: cite the \
file:line where one finding's outcome meets the other's precondition. No \
link in the code, no combination.
"""

# --- Shared blocks, assembled by _build_user_prompt_template below. ---------
_WHAT_TO_LOOK_FOR = """\
# What counts as a combination
- One finding's outcome satisfies a precondition of another: a missing check \
lets state reach the value a second finding needs, or a first issue makes a \
second one reachable by an unprivileged caller.
- Two issues on the same state compound: each alone is bounded, together the \
bound disappears.
For every pair (or small group) of findings that touch the same state, \
function or value, ask: does one make the other reachable, cheaper, larger, \
or permanent?\
"""

_RULES = """\
# Rules
- Combine only findings from the list below, by their number. Do not invent \
new bugs and do not restate one finding on its own.
- Report a combination only if its impact is strictly more severe than every \
finding it combines (for example two Mediums that together cause a High \
impact). A combination at the same severity adds nothing - leave it out.
- The description must name the link: which outcome of finding A satisfies \
which precondition of finding B, with the file:line that shows it.
- If no combination qualifies, return {{"chains": []}}. Most codebases have \
none; an empty list is a normal answer.\
"""

# The doubled braces `{{ }}` are str.format escaping for the literal JSON.
_OUTPUT_FORMAT = """\
# Output format
Return ONLY this JSON object, nothing else:
{{
  "chains": [
    {{
      "combines": [1, 3],
      "title": "short specific name for the combined issue",
      "severity": "critical | high | medium",
      "location": "the file:line of the link between the findings",
      "description": "which finding enables which, and how - verifiable",
      "impact": "what the combination achieves that neither does alone",
      "exploit_steps": ["step 1", "step 2", "..."]
    }}
  ]
}}\
"""


def _build_user_prompt_template(intro: str) -> str:
    """Assemble the chain user prompt from the shared blocks.

    Returns:
        A str.format template with `{findings}` and `{codebase}` placeholders.
    """
    return f"""\
{intro}

{_WHAT_TO_LOOK_FOR}

{_RULES}

{_OUTPUT_FORMAT}

# Findings
{{findings}}

# Codebase
{{codebase}}
"""


CHAIN_USER_PROMPT_TEMPLATE = _build_user_prompt_template(
    intro="Read the verified findings below against the code and report the "
    "combinations whose impact is more severe than any finding alone."
)


def _format_findings(findings: list[Finding]) -> str:
    """Number the findings 1..N as JSON blocks, so chains can name them."""
    return "\n\n".join(
        f"## Finding {i}\n{json.dumps(f.model_dump(exclude={'combines'}), indent=2)}"
        for i, f in enumerate(findings, start=1)
    )


def chain_findings(findings: list[Finding], codebase: str) -> list[Finding]:
    """Find combinations of judged findings that escalate severity.

    Args:
        findings: the judge's final findings.
        codebase: the full codebase blob; only the files these findings are
            about are sent (see codebase.files_for_findings).

    Returns:
        The chained findings, each with `combines` set to its components'
        titles. Combinations that don't name at least two distinct listed
        findings, or whose severity isn't strictly higher than every
        component's, are dropped. Fewer than two findings makes no call.

    Raises:
        llm.UsageLimitError: if the usage limit is hit; the caller carries on
            without chains.
    """
    if len(findings) < 2:
        return []

    texts = [
        " ".join([f.location, f.description, f.impact, *f.exploit_steps])
        for f in findings
    ]
    files = files_for_findings(codebase, texts)
    code = select_files(codebase, files) if files else codebase
    user_prompt = CHAIN_USER_PROMPT_TEMPLATE.format(
        findings=_format_findings(findings), codebase=code
    )
    raw = llm.complete(CHAIN_SYSTEM_PROMPT, user_prompt, json_mode=True, role="chain")

    try:
        data = llm.extract_json(raw)
    except ValueError:
        print("[could not parse the chain pass's reply as JSON — no chains]")
        return []
    if not isinstance(data, dict):
        return []

    chains: list[Finding] = []
    for item in data.get("chains", []):
        if not isinstance(item, dict):
            continue
        numbers = item.get("combines")
        parts = (
            [
                findings[n - 1]
                for n in dict.fromkeys(numbers)
                if isinstance(n, int) and 1 <= n <= len(findings)
            ]
            if isinstance(numbers, list)
            else []
        )
        if len(parts) < 2:
            print(
                f"[skipped a chain that doesn't name two listed findings: {numbers!r}]"
            )
            continue
        try:
            chained = Finding(
                **{k: v for k, v in item.items() if k != "combines"},
                combines=[p.title for p in parts],
            )
        except (ValidationError, TypeError) as err:
            print(f"[skipped a malformed chain] {err}")
            continue
        worst_part = max(_RANK[p.severity] for p in parts)
        if _RANK[chained.severity] <= worst_part:
            print(
                f"[skipped a chain that doesn't raise severity: {chained.title[:70]}]"
            )
            continue
        chains.append(chained)
    return chains
