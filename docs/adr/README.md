# Architecture decision records

Product documentation describes what EvalGate does. These records explain the engineering choices
behind it: dated, argued, and each carrying a **revisit trigger**. A decision with no stated condition
for reopening it is an assumption that has stopped being examined.

## How to read one

Every record has the same sections. The two that matter most are the last two.

**Alternatives considered** is not a courtesy list. A future reader who does not know why the obvious
option was rejected will reintroduce it.

**Revisit trigger** is the condition under which the decision should be reopened. It is a fact about the
world, not a date. "When the managed service's p95 exceeds our budget" is a trigger; "in six months" is not.

## Status vocabulary

| Status | Meaning |
|---|---|
| `proposed` | Argued and written down, not yet ratified by a build that depends on it |
| `accepted` | In force; code is expected to conform |
| `superseded` | Replaced; names its successor and stays as history |

## Index

| ADR | Decision |
|---|---|
| [0001](0001-stack-and-toolchain.md) | Stack and toolchain |
| [0002](0002-core-dependencies-and-dataset-format.md) | Core dependencies and dataset format |
| [0003](0003-results-files-config-and-the-action.md) | Results files, configuration, and the GitHub Action |
| [0004](0004-statistics-chosen-by-measured-error.md) | Statistics chosen by measured error |

Use [TEMPLATE](TEMPLATE.md) for the next one. Number sequentially; never renumber.
