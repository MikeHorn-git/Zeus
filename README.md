# Zeus

![zeus](https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b8/Nicolas_Bertin_-_The_Infant_Zeus_among_Nymphs_-_NG.M.00182_-_National_Museum_of_Art%2C_Architecture_and_Design.jpg/960px-Nicolas_Bertin_-_The_Infant_Zeus_among_Nymphs_-_NG.M.00182_-_National_Museum_of_Art%2C_Architecture_and_Design.jpg)

> [!Warning]
> Claude subscription is required

## Table of content

- [Installation](https://github.com/MikeHorn-git/Zeus#installation)
- [Usage](https://github.com/MikeHorn-git/Zeus#usage)
- [Features](https://github.com/MikeHorn-git/Zeus#features)
- [Credits](https://github.com/MikeHorn-git/Zeus#credits)

## Installation

```bash
git clone https://github.com/MikeHorn-git/Zeus.git
cd Zeus/
```

## Usage

```bash
uv run python -m zeus.check
```

Recommended run:

```bash
# Solana / Rust program
uv run zeus --rust --specialists 3 <target>

# Solidity contracts
uv run zeus --solidity --specialists 3 <target>
```

### Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--rust` / `--solidity` | required | Language of the target. Exactly one: it picks the files loaded (`.rs` / `.sol`) and the specialists that run. |
| `--specialists [N]` | 10 rounds | Fan out the specialist lanes plus the general hunter, `N` rounds per lane, then judge and triage. `3` is enough for routine runs. |
| `--loop [N]` | 5 rounds | General hunter only, `N` rounds, no judge. |
| `--context` | off | One context-aware hunt, no judge. |
| `--patience N` | 2 | Stop a lane after `N` rounds in a row with no new finding. `0` runs every round. |
| `--no-save` | saved | Runs are always saved to `target/runs/` (`--save` is still accepted and does nothing). With `--no-save`, the file is deleted once the run completes; a run cut short keeps it, so it can be resumed. |
| `--resume RUN.json` | off | Continue a `--specialists` run that stopped early (usage limit, crash, Ctrl-C) with its original flags. Only what is missing runs: the lanes' remaining rounds, then judge, chain and triage. |
| `--wait` | off | When the usage window fills up, sleep until it resets (keeping the machine awake) and carry on, instead of stopping. Works with `--specialists` and `--resume`. |
| `--scope PLATFORM` | off | Look up the target's bounty program (`immunefi`) and triage against its assets, impacts and exclusions. `immunefi:<slug>` picks the program by hand. Only with a mode that triages (`--specialists`, `--rejudge`, `--triage`). |
| `--no-triage` | triage on | Skip triage after the judge. |
| `--coverage FILE` | off | An lcov report (e.g. `forge coverage --report lcov`). With `--specialists`, the lanes get a short note listing the state-changing functions no test calls and the branches no test takes. Files the report is older than are skipped. |
| `--no-chain` | chaining on | Skip the chain pass after the judge, which reports findings that combine into a more severe one (e.g. two Mediums that together cause a High impact). |
| `--full-judge` | off | Send the judge the whole codebase instead of only the files the findings are about. |
| `--no-trim` | trim on | Keep test code, plain comments and blank lines in the prompt. |
| `--upstream URL[@ref]` | off | The project the target forks (git URL with an optional tag/branch/commit, or a local directory). With `--specialists`, lanes hunt a fork-focused codebase: files identical to upstream show declarations only, changed lines are marked `N:+`, and duplicate contracts (e.g. flattened libraries) are collapsed. The judge and triage still read the full code. |

The target is the directory to audit, given as a plain argument. An unknown
flag is an error.

### Saved runs

Re-run one step of a saved run, without hunting again:

| Flag | Description |
| --- | --- |
| `--rejudge RUN.json` | Run only the judge on the saved lane findings, e.g. to compare judge models. |
| `--triage RUN.json` | Run only triage on the saved judged findings, optionally with `--scope immunefi`. |
| `--poc RUN.json` | Write and run a proof-of-concept test for each REPORT finding (medium and above), locally in a throwaway copy: Foundry or Hardhat in the project's own suite; Anchor natively in `solana-program-test` (no validator or compiled program; best for logic and state bugs, since tests that need a protocol's full initialization rarely succeed yet). PROVEN needs a passing test that asserts and runs the project's code. The tests and results go to `target/runs/poc-<run>-<timestamp>/`. |
| `--poc-dir DIR` | Where `--poc` keeps throwaway copies, the shared Cargo build and toolchains (default `target/poc-cache`; several GB for Solana; don't move it once toolchains are installed in it). |

```bash
ZEUS_MODEL_JUDGE=fable uv run zeus --rejudge target/runs/run-<timestamp>.json
uv run zeus --triage target/runs/run-<timestamp>.json --scope immunefi
```

### Environment variables

The defaults are benchmarked; these are for experiments.

| Variable | Default | Description |
| --- | --- | --- |
| `ZEUS_MODEL` / `ZEUS_CHEAP_MODEL` | `sonnet` / `haiku` | Main and cheap model. |
| `ZEUS_MODEL_<ROLE>` | per role | Model for one role: `CONTEXT`, `HUNTER`, `SPECIALIST`, `FOLLOWUP`, `JUDGE`, `CHAIN`, `TRIAGE`, `POC`. `SPECIALIST` defaults to `auto` (Haiku while the prompt fits its cheap tier, else Sonnet). |
| `ZEUS_EFFORT_<ROLE>` | `low` for `CONTEXT` and `FOLLOWUP` | Effort level for one role (`low` to `max`, empty for the CLI default). |
| `ZEUS_PROMPT_CACHING` | off | `1` turns prompt caching back on. |
| `ZEUS_TIMEOUT` | `900` | Seconds before one model call times out. |
| `ZEUS_PAUSE_AT` | `0.95` | Pause before the next model call once the 5-hour or 7-day usage window is this full (0-1). The run is saved and can be resumed (or waited out with `--wait`). |
| `ZEUS_POC_RUNNER` | none | Prefix for the PoC test command, e.g. `nix shell nixpkgs#nodejs -c`, or `nix shell nixpkgs#rustup -c` for Anchor (honors the project's `rust-toolchain.toml`). |
| `ZEUS_POC_TIMEOUT` | 600 (Anchor 2400) | Seconds one PoC test run may take. |

Every run ends with a token usage report, split by model and by role, and how full the 5-hour and 7-day usage windows are.

### Usage limit, pause and resume

A `--specialists` run saves a checkpoint after the context, every lane round, the judge, the chain pass and triage. When a usage window reaches `ZEUS_PAUSE_AT` (95%), or the limit is hit, the run stops cleanly and prints the command to continue it:

```bash
uv run zeus --resume target/runs/run-<timestamp>.json         # after the reset
uv run zeus --resume target/runs/run-<timestamp>.json --wait  # or let it wait for the reset
```

## Features

TBD

## Credits

- [0xAsen](https://0xasen.xyz/writing)
- [Exploit-Garbage/Plug](https://github.com/Exploit-Garbage/Plumb)
- [SamarthShykla17](https://github.com/SamarthShukla17/hound)
