# ADR-0002: Core dependencies and the dataset format

- **Status**: accepted
- **Date**: 2026-10-29
- **Deciders**: Mohib
- **Supersedes**: none (resolves two decisions deferred by [ADR-0001](0001-stack-and-toolchain.md))

## Context

B1 needed four things ADR-0001 deliberately left open: how a dataset is stored, how run records
are stored, what validates untrusted input, and what the statistics may depend on. The last one
is not an ordinary dependency question. The project's central claim is that its numbers are
right, and the evidence offered for that is agreement with scipy and statsmodels. If the
implementation imported either, the claim would be circular.

## Decision

### The statistics depend on nothing that implements statistics

`src/evalgate/stats.py` imports stdlib `math` and `statistics`, plus numpy for array
arithmetic, and nothing else. scipy and statsmodels are **test-only**, declared in the dev
group, and are the independent oracle in `tests/oracle/`.

This cost real work: the exact binomial tails and the Clopper-Pearson inversion are written out
here, by bisection on the binomial CDF, rather than taken from `scipy.special`. That is the
price of the claim being worth anything, and it is a price worth paying exactly once in the one
module whose correctness is the product.

numpy is not an exception to this. It supplies array arithmetic for the bootstrap's resampling,
which is a performance concern, not a statistical one; no hypothesis test, interval or
distribution function comes from it.

### Runtime dependencies, with the reason each one earns its place

| Package | Used for | Why not stdlib |
|---|---|---|
| pydantic | Validating dataset items and manifests | Every item is untrusted input from a file. Hand-rolled validation drifts from the model it validates; `extra="forbid"` catching a mistyped field name is the specific behaviour wanted, and writing that by hand for every model is how it stops being done. |
| numpy | Bootstrap resampling | Ten thousand resamples over a few thousand items is a hundred million operations. In pure Python a gate would take minutes, and a slow check gets run less often. |
| jsonschema | The JSON-schema scorer | Writing a JSON Schema validator is a project. A scorer that quietly accepts malformed output is worse than no scorer. |
| typer | The command line | Argument parsing, help text and exit codes with types attached. argparse would work; typer costs one dependency and removes the hand-written plumbing where an exit code gets dropped. |

Four runtime dependencies, each widely used and actively maintained. The dependency ordering rule
was applied to each: stdlib first, then the platform, then an installed dependency.
`levenshtein` is the counter-example that proves it was applied — the edit distance is twenty
lines here rather than a fifth dependency.

### Datasets are JSONL with a manifest; runs are SQLite

Two different storage choices because they are read in two different ways.

A dataset is reviewed by people, in pull requests, so it is JSONL: adding forty cases reads as
forty added lines, where a single JSON array would re-indent the file and bury them. The
manifest beside it carries the version, the declared slice dimensions and a content hash.

The hash covers each item's canonical JSON in file order, not the file's bytes. Hashing bytes
would make a checkout on another platform look like tampering because of line endings, which
trains people to ignore the check.

A run is read by queries — every score for one scorer across two runs, lined up by item — which
is what a relational store is for. SQLite is one file, needs no server, and is in the standard
library, so a check runs the same way on a laptop and in CI.

### Every item must declare provenance and every slice dimension

Both refused when missing, rather than defaulted. A per-slice gate built on items of unknown
origin cannot say anything about any slice, and requiring every declared dimension means a
slice can never be quietly thinner than the dataset that contains it.

## Alternatives considered

- **scipy in the implementation**: rejected, and this is the load-bearing decision of the whole
  slice. It would have saved perhaps eighty lines of exact-binomial work and destroyed the only
  independent evidence the project has that its numbers are right.
- **dataclasses with hand-written validation instead of pydantic**: genuinely close. It would
  have removed a dependency and given finer control over error messages. Lost because the
  validation wanted here is the strict kind — unknown fields refused, enums closed, every
  declared dimension required — and hand-written strictness erodes with each new field.
- **Parquet or SQLite for datasets**: rejected. Both are faster and neither can be reviewed in a
  pull request, which is where a golden dataset earns its trust.
- **JSON array instead of JSONL**: rejected on diff quality alone.
- **A full ORM for run records**: rejected. Four tables and a dozen queries do not need one, and
  it would add a dependency heavier than the four above combined.
- **argparse instead of typer**: viable. Kept typer because the exit-code and help plumbing is
  the kind of code that rots quietly.

## Consequences

The statistics module is longer and slower than one built on scipy. Its exact binomial tails are
`O(n)` per evaluation and the Clopper-Pearson bisection calls them about sixty times, which is
irrelevant at the slice sizes a gate sees and would matter at a million items. If that day
arrives, the fix is a proper incomplete-beta inverse here, not an import.

Four runtime dependencies is a surface to maintain. `uv sync --locked` fails the build when the
lockfile drifts, and `pip-audit` runs as its own CI job rather than inside `check`, because a
gate that needs the network fails for reasons unrelated to the change.

## Revisit trigger

Reopen if a dataset outgrows a reviewable JSONL file — tens of thousands of items, where nobody
reads the diff and the format's advantage is gone. Reopen the SQLite choice if runs need to be
shared between machines, which a single file does badly. Reopen the scipy boundary only if the
oracle is replaced by something equally independent, and never merely for convenience.
