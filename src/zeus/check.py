"""Smoke test: prove your setup can reach a model before running a full scan.

    python -m zeus.check

It checks that the Claude Code CLI is installed, shows which model is
configured, and makes one tiny real call through it. If anything is off it says
exactly what to fix in one line - not a traceback.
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

    print(f"cli:   {cli}")
    print(f"model: {llm.MODEL}")

    print("\nCalling the model...")
    try:
        reply = llm.complete(
            "You are a helpful assistant.", "Reply with exactly: ready", json_mode=False
        )
    except Exception as err:  # noqa: BLE001 - we want a friendly one-liner, not a trace
        msg = str(err)
        if "model" in msg.lower() and (
            "not found" in msg.lower() or "unknown" in msg.lower()
        ):
            print(f"  the model '{llm.MODEL}' is not one your CLI serves.")
            print("  Set ZEUS_MODEL to a valid alias (sonnet, opus, haiku) or full id.")
        else:
            print(f"  call failed: {msg}")
        return

    print(f"reply: {reply.strip()!r}")
    if "ready" in reply.lower():
        print("\nAll set - the CLI, your login, and the model all resolve.")
    else:
        print("\nGot a reply, so the chain resolves - the exact text just varied.")


if __name__ == "__main__":
    main()
