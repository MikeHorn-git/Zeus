# AI for Web3 Security: Zero to Hero

A hands-on course that takes you from *"how do I start with AI in web3 security?"*
to building, measuring, and improving your own AI bug-hunting harness around a
frontier model.

You don't get a finished tool. You become someone who builds and improves these
systems — and who keeps going long after the last module.

## The arc

Same target codebase (SecondSwap) scanned across all four modules. The detection
curve climbs from *a few* bugs to *most*.

- **Module 1 — your first harness.** One reasoning agent → structured findings.
  Honest baseline on the target: catches a few.
- **Module 2 — context + loop.** A protocol-context pass plus an exclusion
  loop that tells each round what earlier rounds already found.
- **Module 3 — an orchestrated harness.** Five specialist agents plus the
  general hunter, run in parallel, and a judge that checks every finding
  against the code. Catches more than half.
- **Module 4 — a measured harness + the launchpad** _(coming next)_. Recall against ground truth,
  honestly, plus the self-improvement loop handed over as a transferable method.

## The tool you build: `zeus`

One Python package that grows a module at a time. Built on the Claude Code CLI
as its model backend — for pedagogy (learn the primitives), determinism (code
doesn't improvise), and ownership (you own the wrapper). It drives `claude -p`
under the hood, so it uses your existing Claude Pro/Max login — no API key.

## Layout

- `zeus/` — the harness you build, module by module.
- `target/` — the SecondSwap contracts under test (constant across modules).
- `modules/` — the per-module build guides.

## Setup

```bash
python3 -m venv .venv          # some systems alias this as `python`
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows (PowerShell or cmd)
pip install -r requirements.txt
```

Zeus uses the [Claude Code](https://claude.com/claude-code) CLI as its model
backend, so there is **no API key and no `.env` to set up**. Install the
`claude` CLI and log in once (a Claude Pro or Max subscription is enough — an
API key also works if you have one); zeus just shells out to it.

The model is chosen in `zeus/llm.py` via `MODEL`, which defaults to `sonnet`
(large context window, cheap per call). Override it per run with the
`ZEUS_MODEL` environment variable — e.g. `ZEUS_MODEL=opus` for a sharper,
pricier pass, or any Claude Code model alias / full id. Swap the model, keep
the method. Run `python -m zeus.check` to confirm the CLI, your login, and the
model all resolve.

## Run it

Run these from the repo root, so `zeus` resolves as a package:

```bash
python -m zeus.run                    # Module 1: one agent, one pass over the bundled SecondSwap
python -m zeus.run path/to/contracts  # same, on a directory you choose
python -m zeus.run --context          # Module 2: protocol context + one context-aware pass
python -m zeus.run --loop             # Module 2: context + 5-round exclusion loop (--loop 3 for fewer)
python -m zeus.run --specialists      # Module 3: 5 specialists + hunter, 10 rounds each, + judge (--specialists 5 = 5 rounds per lane)
```

Every run makes real model calls through the `claude` CLI, drawing on your
Claude subscription usage (each call also boots a fresh CLI session, which adds
a few seconds and some cached-prompt overhead per call). `--specialists` is the
heaviest — five specialist lanes plus the hunter, many rounds each, ~35 minutes
(each specialist prints a line per round). Start with a plain `python -m zeus.run` to get a feel for the cost before reaching for `--specialists`.
