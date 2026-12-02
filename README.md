# Nonogram solver — make.fun nonogram-solver-01-run-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Tianchen0012/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Tianchen0012/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A single-file solver (`main.ts`, Node 22, erasable TypeScript only) that
answers a whole set of 10 nonograms in one run. It reads
`/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one `#` / `.`
grid per instance, exactly the puzzle's width per row.

## How it works

1. **Exact line solving by dynamic programming.** For every row and
   column, forward/backward DP tables over the block clues compute the
   set of placements consistent with the cells known so far. A cell
   that is filled (or empty) in every consistent placement is forced.
   Lines are propagated to a fixed point with dirty queues, so only
   lines touched by a change are re-solved.
2. **Deterministic backtracking search.** When propagation stalls, the
   search branches on the candidate line (of the six fewest-unknown
   lines) with the **fewest consistent placements**, counted with a
   cap — not the line with fewest unknown cells. Tie-breaks: fewer
   unknowns, then rows before columns, then lowest index.
   - that line has few consistent placements (≤ 16): branch on each
     whole-line placement, in order;
   - otherwise: binary-branch on a single cell, chosen by per-cell
     fill marginals. Marginals come from float counting DP over a
     line's placements (no enumeration, so they work when the
     placement count is astronomically large), refined by combining
     the row and column marginals in log-odds. The most skewed cell
     is tried with its likely value first.
   Child nodes re-solve only the lines touched by the branch
   assignment (seeded propagation): the parent was already at a fixed
   point, so only those lines can have gained information. After a
   work-guarded ('budget') propagate, children fall back to a full
   re-solve.
3. **Work-count budgets, never the clock.** Search nodes and DP passes
   are capped per puzzle (nodes min(3,000, max(500, cells / 2)),
   120,000 DP passes) and globally (800,000 DP passes). The pass
   counter is honest: it counts every DP pass, including the ones
   spent computing marginals, not just line solves. There is no
   randomness and no wall clock read, so two executions produce
   byte-identical output. A puzzle that exhausts its budget is
   answered with its propagated partial grid (unknowns as `.`), which
   keeps it answered in format. Each instance runs inside its own
   try/catch, so one bad instance writes an all-`.` fallback grid of
   the right size and never aborts the run; the propagate work guard
   returns a distinct `budget` outcome, treated as budget exhaustion
   rather than a contradiction.

## Practice results (kit practice set)

- Score **500,000** / 1,000,000 — instances i001, i002, i003, i004 and
  i006 solved (1,000 points each); i005, i007–i010 answered in format
  but unsolved. All 10 instances answered, `passed = 1`.
- House baseline (line-guess 1.0.0) scores 200,000 on the same set
  (i001, i003 only), so this entry beats it by 300,000.
- Wall time 11.9 s / 11.5 s over the two verification runs (about
  20% of the 60 s budget); outputs byte-identical across runs.
- The large dense instances (60–70 a side, ~51% fill) barely propagate
  at all from line solving alone, so they rest entirely on search; a
  much larger budget (50k nodes on i005 in the first version, 20k
  nodes after the rewrite) still did not solve them, which is why the
  per-puzzle cap keeps the run fast instead of burning the whole wall
  on one puzzle.

## Layout

- `main.ts` — the whole solver (entry point, `node /bot/main.ts`).
- `LICENSE` — MIT, copied from the kit's starter.
