"""Smoke test: prove your setup can reach a model before running a full scan.

    python -m zeus.check

It checks that the Claude Code CLI is installed, shows which model each role
is routed to, and makes one tiny real call per distinct model. If anything is
off it says exactly what to fix in one line - not a traceback.
"""

import shutil

from . import llm  # importing the package loads an optional .env


def main() -> None:
    cli = shutil.which(llm.CLAUDE_BIN)

    if cli is None:
        print(
            f"'{llm.CLAUDE_BIN}' CLI not found on PATH. Zeus uses the Claude Code "
            "CLI as its model backend - install it and log in (Claude Pro/Max is "
            "enough, no API key needed), then re-run this check."
        )
        return

    print(f"cli:    {cli}")
    print(f"models: {llm.describe_routing()}")

    # One call per distinct model, through the first role that uses it - a run
    # can touch two models (main + cheap), and either one could be misnamed.
    roles_by_model: dict[str, str] = {}
    for role, model in llm.ROLE_MODELS.items():
        roles_by_model.setdefault(model, role)

    for model, role in roles_by_model.items():
        print(f"\nCalling {model} (role {role})...")
        try:
            reply = llm.complete(
                "You are a helpful assistant.",
                "Reply with exactly: ready",
                json_mode=False,
                role=role,
            )
        except Exception as err:  # noqa: BLE001 - we want a friendly one-liner, not a trace
            msg = str(err)
            if "model" in msg.lower() and (
                "not found" in msg.lower() or "unknown" in msg.lower()
            ):
                print(f"  the model '{model}' is not one your CLI serves.")
                print(
                    "  Set ZEUS_MODEL / ZEUS_CHEAP_MODEL (or ZEUS_MODEL_<ROLE>) to a "
                    "valid alias (sonnet, opus, haiku) or full id."
                )
            else:
                print(f"  call failed: {msg}")
            return
        print(f"reply: {reply.strip()!r}")

    print("\nAll set - the CLI, your login, and every routed model resolve.")


if __name__ == "__main__":
    main()
