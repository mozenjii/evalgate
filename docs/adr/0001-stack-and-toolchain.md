# ADR-0001: Stack and toolchain

- **Status**: accepted
- **Date**: 2026-10-24 (proposed), 2026-10-29 (accepted)
- **Deciders**: Mohib
- **Supersedes**: none

## Context

evalgate needs a reproducible workspace and a verification pipeline before any product code,
because every later quality claim rests on checks that run unattended. The scaffold chose a default so
B0 could start; this record states it, so it can be challenged rather than inherited.

## Decision

**Python 3.12, with uv, ruff, pyright and pytest.** Public code lives at the repository
root (`src/`, `tests/`, `tools/`, `pyproject.toml`); public architecture decisions live in
`docs/adr/`.

| Concern | Choice | Why this one |
|---|---|---|
| Language | Python, `requires-python = ">=3.11"` | The model SDKs, the evaluation ecosystem and, decisively, the statistics libraries this project is built on (scipy, statsmodels) are Python-first. It is also the language the work is expected to be read in. |
| Runtime | 3.12 pinned in `.python-version`, 3.11 floor tested in CI | 3.12 for speed and better error messages; the 3.11 floor is tested rather than claimed. |
| Environment | uv 0.13.6, `uv.lock` committed | Resolves and installs in seconds, pins the interpreter itself rather than assuming the machine's, and `--locked` turns drift into a red build. |
| Lint and format | ruff 0.14.2, one tool for both | Two tools disagreeing about the same file is a permanent small tax. Rule set includes security (`S`), required annotations (`ANN`) and docstrings (`D`). |
| Types | pyright 1.1.406, `strict` | Strict from the first commit; it is never retrofitted later. Strictness is how the statistics code's edges get proved cheaply. |
| Tests | pytest 8.4.2, coverage >= 80% lines and branches | Branch coverage because a line is not a path. `xfail_strict` so an expected failure that starts passing is a build error, not a shrug. |
| One command | `tools/check.py`, plain Python | No task-runner dependency and no Makefile, which Windows does not have. CI runs this same script, so the two cannot diverge. |

Layout: the repository root holds the public project because that is what a reader
expects to find there. Internal planning notes remain outside the public release; this
directory contains the decision records selected for public reference.

- **Persistence, hosting, model providers and other vendors:** still not chosen. Each is
  its own ADR when it is needed, with a revisit trigger.

## Alternatives considered

- **Python (uv, ruff, pyright, pytest)**: chosen. The model SDKs, evaluation, retrieval and
  fine-tuning ecosystems are Python-first, and it is the expected language for AI-engineer roles.
  The decisive point was narrower than ecosystem size: this project's core is a paired
  non-inferiority comparison that has to be checked against an independent implementation, and
  scipy and statsmodels are that implementation. Writing it elsewhere would mean reimplementing
  the oracle too, which defeats the purpose of having one.
- **TypeScript (pnpm, Biome, Vitest)**: the one stack the scaffold builds and tests end to end, and the
  language of the owner's other products. Lost on library fit, as expected: there is no
  equivalent of scipy/statsmodels to check the statistics against, so the gate's central claim
  would rest on code with no second opinion behind it.
- **Python core with a TypeScript UI**: possible later without changing B0; a UI is not needed until B3.
- **mypy instead of pyright**: rejected. pyright's strict mode is stricter by default and reports
  unknown types rather than inferring `Any`, which is the failure mode that matters in code
  handling arrays of numbers. Cost: pyright needs Node, which is present here and on CI runners.
- **nox or a Makefile for the check command**: rejected. nox adds a dependency to run the gates
  that enforce dependencies; make is absent on the development machine. A ninety-line Python
  script has neither problem and prints why each gate exists as it runs.
- Machine state at scaffold time: Python 3.11.9 present, `uv` not installed. Both resolved in B0:
  uv 0.13.6 installed, interpreter pinned to 3.12, 3.11 floor verified.

Decisions deferred, each its own ADR when needed: judge model provider, dataset storage format (JSONL, Parquet or SQLite), statistics library, CI integration surface.

## Consequences

Strict types and a single formatter make early work slower and later refactors cheaper. Running a fresh
checkout's full check becomes a milestone gate. The cost is a pinned toolchain that must be bumped on purpose.

## Revisit trigger

Reopen when the full local check exceeds ninety seconds on the owner's machine, when a required library
no longer supports the pinned runtime, or when the owner decides the product needs a stack this one cannot host.
