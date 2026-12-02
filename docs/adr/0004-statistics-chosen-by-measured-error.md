# ADR-0004: Statistics chosen by measured error, not by argument

- **Status**: accepted
- **Date**: 2026-11-09
- **Deciders**: Mohib (approved the S2 scope and delegated method selection)
- **Supersedes**: the binary-interval part of [ADR-0002](0002-core-dependencies-and-dataset-format.md)
  and decision 9 of [ADR-0003](0003-results-files-config-and-the-action.md)

## Context

The approved S2 design said: settle the interval and the correction across slices by measuring
them. The measurement found the shipped statistics wrong in three
places, two of them worse than the design suspected.

## Decisions

1. **Binary scorers use Tango's score interval.** Exact enumeration at a true difference of
   exactly `-delta`: the conditional interval passed such slices up to 48% of the time when
   every disagreement favoured the baseline (a change that breaks and fixes nothing), and the
   error *grew* with n. Tango's worst case on the same grid is about 3%; Newcombe's hybrid
   reached 8% by simulation. Tango also inverts a test, so its p-values agree with its interval
   exactly, which the correction needs.
2. **Continuous scorers keep BCa, behind a count bound.** BCa had the most power of the methods
   tried, but passed slices at the margin 100% of the time when nothing moved (the old
   collapse to `[0, 0]`), ~19% with one moved item, ~11% with two, 5-7% with three to six, and
   ~3% from eight up. Below 8 moved items evalgate now uses an exact Clopper-Pearson bound on
   the share of items that moved down or up, valid at any n because scores are in `[0, 1]`.
   An identical non-zero shift on every item gets an analogous bound instead of a point.
3. **Two errors, two controls.** False pass needs no correction: "ok" requires every gate slice
   to pass (intersection-union). False fail is controlled with Holm on each gate slice's
   one-sided p-value at its own margin; watch slices use Benjamini-Hochberg. A slice is
   `regressed` only when its interval says so *and* its adjusted p-value agrees; the report
   names any slice the correction held back.
4. **McNemar is removed.** It tested "no difference", which is not the gate's question, and
   nothing read it.
5. **The error rates are published from a committed, seeded script** (`tools/error_rates.py` →
   `docs/error-rates.md`), and a CI job fails if the committed file differs from what the code
   produces.

## Alternatives measured and rejected

- **Newcombe's hybrid score interval** (binary): up to 8% false pass at the margin.
- **Student t and bootstrap-t** (continuous): no better than BCa on zero-inflated data;
  bootstrap-t reached 38% at n=10.
- **Betting (e-value) confidence sequences** (continuous): valid at every n by construction,
  but almost no power below n=200 on realistic data.
- **Tango on fractional counts** (continuous): valid, power near zero at n <= 40.
- **A flat minimum n for continuous slices**: wrong shape; a 500-item slice where nothing moved
  is genuinely safe, and the count bound says so.

## Consequences

- Binary intervals are slightly wider in the one-sided case; the triage example's warranty
  slice reads `-60.0 (-73.7 to -44.6)` instead of `(-60.0 to -42.9)`.
- Continuous slices where few items moved are usually "not guarded" until the slice is large;
  that is the honest answer, and the report says what each slice rules out.
- Tango's false-fail rate reaches about 5% in the one-sided case at n=200 (nominal 2.5%). It is
  published, not hidden; false fail is the cheaper error.
- `MIN_MOVED_FOR_BOOTSTRAP = 8` is measured, not derived. The script re-measures it.

## Revisit trigger

Reopen decision 2 if real data shows BCa above ~4% at the margin with eight or more moved items,
or if a continuous scorer outside `[0, 1]` is ever needed. Reopen decision 1 if an exact
unconditional interval becomes cheap enough to compute per slice.
