"""The shape of a finding.

A free-text answer is hard to trust and impossible to score. So we force the
model to fill in a fixed structure. This `Finding` model is that structure: it
is both the contract we hand the model ("return exactly these fields") and the
validator we run on whatever comes back.

Using pydantic gives us free validation — if the model omits a field or invents
a severity, construction fails loudly instead of poisoning our results.
"""

from typing import Literal

from pydantic import BaseModel, Field

# The impact ladder. Keeping severity to a fixed set makes findings comparable
# and forces the model to commit to how bad each bug is.
Severity = Literal["critical", "high", "medium", "low"]


class Finding(BaseModel):
    """One vulnerability the agent claims to have found.

    Every field earns its place: together they are enough for a human to judge
    the finding without re-reading the whole codebase.

    The model never sees this class; it sees the JSON template in agent.py. This
    schema only validates what comes back — keep the two field lists in sync.

    Note: the per-field descriptions below document the schema for humans. The
    model is guided only by the hand-written JSON template in agent.py, so keep
    the two consistent.
    """

    title: str = Field(description="Short, specific name for the bug.")

    severity: Severity = Field(
        description="Impact level: critical, high, medium, or low."
    )

    location: str = Field(
        description="Where it lives — e.g. 'SecondSwap_Marketplace.sol:212' "
        "or a function name. Be precise enough to find it."
    )

    description: str = Field(
        description="What the bug is: the flawed logic, in plain terms."
    )

    impact: str = Field(
        description="What an attacker gains or what breaks — the 'so what'."
    )

    exploit_steps: list[str] = Field(
        description="Concrete, ordered steps to trigger the bug."
    )

    combines: list[str] = Field(
        default_factory=list,
        description="For a chained finding (see chain.py): the titles of the "
        "findings it combines. Empty for an ordinary finding.",
    )


class JudgeDecision(BaseModel):
    """What the judge did with one pooled (pre-judge) finding.

    Every pooled finding gets one: kept - it went into a final finding, which
    `into` numbers (1-based, in the judge's output order); several kept
    decisions into the same number are a merge - or dropped, with the reason.
    Validates what judge.py's JSON template asks for - keep in sync.
    """

    pool: str = Field(description="The pooled finding's id, e.g. 'P3'.")

    action: Literal["kept", "dropped"] = Field(
        description="kept (into a final finding) or dropped."
    )

    into: int | None = Field(
        default=None, description="For kept: the final finding's number."
    )

    reason: str = Field(
        default="", description="For dropped: which rule, and the deciding code."
    )


# Triage's own ladder: one step below "low" for things worth knowing but not
# worth a bounty (e.g. impact only on an outside consumer of an oracle).
TriageSeverity = Literal["critical", "high", "medium", "low", "informational"]


class TriageFacts(BaseModel):
    """The facts triage's model reports about one judged finding.

    triage.py turns them into a verdict with fixed rules, so the model never
    decides REPORT/DROP itself. Validates what triage.py's JSON template asks
    for - keep in sync.
    """

    trigger: Literal[
        "anyone", "outside_role", "operator_routine", "operator_malicious"
    ] = Field(description="Who can trigger it (see triage._QUESTIONS).")

    trigger_check: str = Field(
        default="", description="The file:line of the access check on the path."
    )

    impact: Literal[
        "theft",
        "permanent_lock",
        "temporary_freeze",
        "wrong_accounting",
        "griefing",
        "none",
    ] = Field(description="What the finding actually achieves.")

    impact_severity: TriageSeverity = Field(
        description="The severity that confirmed impact deserves."
    )

    outside_only: bool = Field(
        default=False,
        description="True if only outside consumers are affected, with no "
        "funds at risk in the protocol.",
    )

    intended_quote: str = Field(
        default="",
        description="Exact text of a comment or doc in the code saying the "
        "behavior is deliberate; empty if none.",
    )

    in_scope: bool | None = Field(
        default=None,
        description="With program rules listing assets: is the code in scope?",
    )

    listed_impact: str = Field(
        default="",
        description="With program rules listing impacts: the exact listed "
        "impact that matches, or empty.",
    )

    listed_severity: TriageSeverity | None = Field(
        default=None, description="The severity the program lists that impact at."
    )

    exclusion: str = Field(
        default="",
        description="With program rules: the exact exclusion text that covers "
        "this finding, or empty.",
    )

    reason: str = Field(default="", description="The deciding facts, citing file:line.")


class TriageVerdict(BaseModel):
    """Whether one judged finding is worth reporting to a bug bounty program.

    The judge already decided the finding is real; triage decides whether it
    pays. Validates what triage.py's JSON template asks for - keep in sync.
    """

    verdict: Literal["REPORT", "DOWNGRADE", "DROP"] = Field(
        description="REPORT as-is, DOWNGRADE (real but less severe), or DROP."
    )

    severity: TriageSeverity = Field(
        description="The severity a bounty program would assign."
    )

    trigger: str = Field(
        description="Who can trigger it, e.g. 'any user' or 'admin only'."
    )

    reason: str = Field(
        description="The deciding fact, citing the file:line that shows it, "
        "and the matching listed impact when program rules list impacts."
    )

    rule: str = Field(
        default="",
        description="The triage rule that decided the verdict (triage.RULES).",
    )

    facts: dict = Field(
        default_factory=dict,
        description="The TriageFacts the verdict was derived from, with "
        "unverified quotes cleared.",
    )
