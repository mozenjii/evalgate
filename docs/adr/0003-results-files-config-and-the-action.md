# ADR-0003: Results files, the config file, and the pull-request action

- **Status**: accepted
- **Date**: 2026-11-06
- **Deciders**: Mohib (approved the S1 redesign)
- **Supersedes**: the run-storage part of [ADR-0002](0002-core-dependencies-and-dataset-format.md)

## Context

The first build stored runs in SQLite and drove everything from command-line flags. Neither
survives contact with CI: a CI machine is discarded after each job, so a local database never
holds a baseline, and a check whose tolerances live in flags is a check whose tolerances nobody
reviews. S1 rebuilt the path from a pull request to a verdict around those two facts.

## Decisions

1. **Runs are results files, not database rows.** JSONL, one item per line, optional header. A
   file survives CI as an artifact, diffs readably, and can be written by any pipeline in any
   language, which is what lets evalgate judge outputs it did not produce. SQLite is removed
   rather than kept alongside, so there is one source of truth.
2. **Scoring happens at comparison time, against the current dataset.** A results file holds
   outputs only. Adding or fixing a scorer does not invalidate old runs.
3. **Each result records a hash of the input it answered.** In CI the baseline runs from the base
   commit's checkout. If a pull request edits an item's input, the two outputs answer different
   questions; such items are excluded and listed rather than paired.
4. **A crash scores as a failure, not a missing item.** Leaving errors out would make a change
   that crashes on a slice look like a change that made the slice smaller.
5. **`evalgate.toml` holds everything a person decides**, checked against the dataset at load.
   Tolerance has no default. Unknown keys, unknown slices, and one slice claimed twice for one
   scorer are refused at load, not discovered as a missing line in a report.
6. **Every configured slice gets a line in the report**, including empty and one-item slices,
   reported as gaps. Each line says what drop its data can rule out.
7. **Exit codes apply a policy.** 0 ok, 1 regressed, 2 not guarded under `on_inconclusive = "fail"`,
   3 misuse. The default policy is `warn`, approved by Mohib on 2026-11-06: a slice that cannot
   answer is reported loudly and never as a pass, but does not block the build by default,
   because at realistic sizes most slices start out unable to answer.
8. **The action installs evalgate into the workflow's own Python**, not an isolated tool
   environment. The target runs in evalgate's process and needs the project's dependencies.
9. **The cross-slice correction is removed until it is right.** The old code applied Holm to
   McNemar p-values, which test the wrong hypothesis and never reached the verdict. Until S2
   implements the two-error model, the report says plainly that no correction is applied.

## Alternatives considered

- **Keep SQLite as a local index beside the files**: rejected for now; two stores of the same run
  disagree eventually, and nobody has asked for local history.
- **Score at run time and store scores in the file**: rejected; it ties a run to the scorers of
  the day and breaks ingest from other pipelines.
- **Exclude crashed items**: rejected for the reason in decision 4.
- **Install the action into an isolated environment with `uv tool`**: tried first; rejected
  because a real target importing its project's libraries would fail inside it.
- **A third-party "sticky comment" action**: rejected; `gh api` on the runner does it in a dozen
  lines with no extra supply-chain dependency.

## Consequences

Users of the earlier CLI flags have to move to a config file; there are none outside this
repository. The PR-comment step cannot be exercised by this repository's own push-triggered CI,
because a push has no pull request. At the time of this record, it had not yet been exercised on a
live pull request.

## Revisit trigger

Reopen decision 1 if anyone needs to query history across many runs. Reopen decision 7's default
if real users find `warn` hides too much.
