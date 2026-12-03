// Nonogram solver v3 for make.fun nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving by dynamic programming (for every line, the
// set of placements consistent with the cells known so far; a cell forced
// in every placement is fixed), propagated to a fixed point over rows and
// columns, then a belief-propagation pass that estimates, for every cell,
// how likely it is to be filled, and a deterministic decimation search
// that branches on the single unknown cell whose belief is most extreme
// (closest to 0 or 1), trying the believed value first and backtracking on
// contradiction. This replaces v2's whole-line placement branching: on the
// practice set the large puzzles have thousands of placements per line, so
// branching on a line never narrows anything, while branching on the most
// believed cell, guided by the joint row/column beliefs, walks almost
// straight to a solution. All budgets are counted in work units (DP passes
// and search nodes), never in wall-clock time, and there is no randomness,
// so two executions produce byte-identical output.
//
// Entry point: node /bot/main.ts (Node 22, erasable TypeScript only).
// Reads  /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR) and writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one '#' / '.' grid
// per instance, exactly the puzzle's width per row.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, counted in DP passes: one forward or backward DP pass over
// one row or column is one unit. Every DP pass increments the counter, so
// the budget reflects the real work. Deterministic: the same puzzle always
// spends the same work, so the answer never depends on machine speed or
// the clock. Sized from the practice set (which uses about 1.37M passes
// total): a per-puzzle cap so no single puzzle can starve the rest of the
// set, plus a global cap as a backstop.
const MAX_PASSES_TOTAL = 2000000;
const PASSES_PER_PUZZLE = 1000000;
const NODES_PER_PUZZLE = 50000;

// Belief propagation: iterations and damping. 60 iterations with damping
// 0.3 is the configuration that solves all ten practice puzzles; a higher
// damping or fewer iterations leaves the hardest puzzle (i008) unsolved,
// and more iterations are slower without helping.
const BP_ITERS = 60;
const BP_DAMP = 0.3;

let passCount = 0;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const first = lines[0].trim().split(/\s+/).map(Number);
  const w = first[0];
  const h = first[1];
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0 || w > 1000 || h > 1000) {
    throw new Error('bad puzzle size');
  }
  const clue = (l: string): number[] => {
    const t = l.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y] ?? ''));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x] ?? ''));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving by DP.
//
// For a line of length n with block clues b[0..m-1] and known cells
// (UNKNOWN / FILLED / EMPTY):
//   - fwd[i][p] = number of ways to place the first i blocks inside
//     cells [0, p);
//   - bwd[i][p] = number of ways to place blocks i..m-1 inside
//     cells [p, n).
// Prefix sums of filled/empty cells make the block-feasibility test O(1).
// Reachability is fwd > 0 / bwd > 0, so one pair of recurrences serves
// line solving. A cell can be filled when some block covers it in a
// placement the tables allow; it can be empty when some split of the
// blocks around it is allowed. A cell with exactly one possibility is
// forced. Counts are capped (cap <= 0 means uncapped); a capped count
// that reaches cap + 1 just means "more than cap".
// ---------------------------------------------------------------------------

// Scratch tables, reused across calls (single-threaded, never re-entrant).
let fwd: number[] = [];
let bwd: number[] = [];
let reachF: boolean[] = [];
let reachG: boolean[] = [];
let fillPref: number[] = [];
let emptyPref: number[] = [];
let cellFill: boolean[] = [];
let cellEmpty: boolean[] = [];
// Positions solveLine fixed in the line it just solved (first `fixed`
// entries are valid). Lets propagate find changed cells without copying.
let newlyFixed: number[] = [];

function ensureLineScratch(m: number, n: number): void {
  const need = (m + 1) * (n + 1);
  if (fwd.length < need) {
    fwd = new Array(need);
    bwd = new Array(need);
    reachF = new Array(need);
    reachG = new Array(need);
  }
  if (fillPref.length < n + 1) {
    fillPref = new Array(n + 1);
    emptyPref = new Array(n + 1);
  }
  if (cellFill.length < n) {
    cellFill = new Array(n);
    cellEmpty = new Array(n);
  }
  if (newlyFixed.length < n) newlyFixed = new Array(n);
}

function setLinePrefixSums(line: number[], n: number): void {
  fillPref[0] = 0;
  emptyPref[0] = 0;
  for (let j = 0; j < n; j++) {
    fillPref[j + 1] = fillPref[j] + (line[j] === FILLED ? 1 : 0);
    emptyPref[j + 1] = emptyPref[j] + (line[j] === EMPTY ? 1 : 0);
  }
}

// Forward DP counts (one DP pass, one work unit). Requires the prefix sums
// for the line (setLinePrefixSums). The returned array is scratch: it
// stays valid only until the next forward pass.
function forwardCounts(b: number[], line: number[], n: number, cap: number): number[] {
  passCount++;
  const m = b.length;
  const stride = n + 1;
  const C = fwd;
  for (let p = 0; p <= n; p++) C[p] = fillPref[p] === 0 ? 1 : 0;
  for (let i = 1; i <= m; i++) {
    const row = i * stride;
    const prev = (i - 1) * stride;
    C[row] = 0;
    for (let p = 1; p <= n; p++) {
      let v = 0;
      if (line[p - 1] !== FILLED) v += C[row + p - 1];
      const s = p - b[i - 1];
      if (s >= 0 && emptyPref[s + b[i - 1]] - emptyPref[s] === 0) {
        if (s === 0) {
          if (i === 1) v += 1;
        } else if (line[s - 1] !== FILLED) {
          v += C[prev + s - 1];
        }
      }
      C[row + p] = cap > 0 && v > cap ? cap + 1 : v;
    }
  }
  return C;
}

// Backward DP counts (one DP pass, one work unit). Same capping rule as
// forwardCounts; the returned array is scratch, valid only until the next
// backward pass.
function backwardCounts(b: number[], line: number[], n: number, cap: number): number[] {
  passCount++;
  const m = b.length;
  const stride = n + 1;
  const D = bwd;
  for (let p = 0; p <= n; p++) D[m * stride + p] = fillPref[n] - fillPref[p] === 0 ? 1 : 0;
  for (let i = m - 1; i >= 0; i--) {
    const row = i * stride;
    const next = (i + 1) * stride;
    D[row + n] = 0;
    for (let p = n - 1; p >= 0; p--) {
      let v = 0;
      if (line[p] !== FILLED) v += D[row + p + 1];
      const e = p + b[i];
      if (e <= n && emptyPref[e] - emptyPref[p] === 0) {
        if (e === n) {
          if (i === m - 1) v += 1;
        } else if (line[e] !== FILLED) {
          v += D[next + e + 1];
        }
      }
      D[row + p] = cap > 0 && v > cap ? cap + 1 : v;
    }
  }
  return D;
}

// Fill the reachability tables for one line from the counting DP (cap 1:
// only zero vs non-zero matters). `line` holds UNKNOWN/FILLED/EMPTY per
// cell. Returns false when no placement is consistent (contradiction).
function buildLineTables(b: number[], line: number[], n: number): boolean {
  const m = b.length;
  const stride = n + 1;
  ensureLineScratch(m, n);
  setLinePrefixSums(line, n);
  const C = forwardCounts(b, line, n, 1);
  const D = backwardCounts(b, line, n, 1);
  const need = (m + 1) * stride;
  for (let k = 0; k < need; k++) {
    reachF[k] = C[k] > 0;
    reachG[k] = D[k] > 0;
  }
  return reachF[m * stride + n];
}

// Solve one line in place. `line` is a view of the grid (a copied array
// for rows, a gathered array for columns; the caller writes results back).
// Returns -1 on contradiction, else the number of cells newly fixed.
function solveLine(b: number[], line: number[], n: number): number {
  if (!buildLineTables(b, line, n)) return -1;
  const m = b.length;
  const stride = n + 1;
  for (let j = 0; j < n; j++) {
    cellFill[j] = false;
    cellEmpty[j] = false;
  }
  // Cells that can be filled: every block start allowed by prefix/suffix.
  for (let i = 0; i < m; i++) {
    for (let s = 0; s + b[i] <= n; s++) {
      if (emptyPref[s + b[i]] - emptyPref[s] !== 0) continue;
      // Prefix: first i blocks before s, with a separator cell.
      let pre = false;
      if (i === 0) pre = fillPref[s] === 0;
      else if (s > 0 && reachF[i * stride + s - 1] && line[s - 1] !== FILLED) pre = true;
      if (!pre) continue;
      // Suffix: remaining blocks after this one, with a separator cell.
      const e = s + b[i];
      let suf = false;
      if (i === m - 1) suf = fillPref[n] - fillPref[e] === 0;
      else if (e < n && line[e] !== FILLED && reachG[(i + 1) * stride + e + 1]) suf = true;
      if (!suf) continue;
      for (let j = s; j < e; j++) cellFill[j] = true;
    }
  }
  // Cells that can be empty: some split of the blocks around the cell.
  for (let j = 0; j < n; j++) {
    for (let i = 0; i <= m; i++) {
      if (reachF[i * stride + j] && reachG[i * stride + j + 1]) {
        cellEmpty[j] = true;
        break;
      }
    }
  }
  let fixed = 0;
  for (let j = 0; j < n; j++) {
    if (line[j] !== UNKNOWN) continue;
    if (cellFill[j] && !cellEmpty[j]) {
      line[j] = FILLED;
      newlyFixed[fixed++] = j;
    } else if (cellEmpty[j] && !cellFill[j]) {
      line[j] = EMPTY;
      newlyFixed[fixed++] = j;
    } else if (!cellFill[j] && !cellEmpty[j]) {
      return -1;
    }
  }
  return fixed;
}

// ---------------------------------------------------------------------------
// Grid propagation.
// ---------------------------------------------------------------------------

function gridIndex(p: Puzzle, x: number, y: number): number {
  return y * p.w + x;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Propagate line solving to a fixed point. Mutates `grid`.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'. 'budget' means
// the work guard tripped before the fixed point: the grid is still
// consistent as far as solved, just not fully propagated, so the caller
// treats it like 'stuck' and branches from it (it is NOT a
// contradiction).
//
// `seedRows` / `seedCols` optionally restrict the initial dirty set: when
// the caller knows the grid was already at a fixed point and only the
// seeded lines can have gained information (a search child, whose grid
// differs from its parent only on those lines), only they are re-solved
// and the fixed point is reached through the dirty queue. With no seeds
// every line starts dirty. Uses dirty queues so only lines touched by a
// change are re-solved. Scratch arrays are module level so a propagate
// allocates nothing.
let propRowDirty: boolean[] = [];
let propColDirty: boolean[] = [];
let propRowQueue: number[] = [];
let propColQueue: number[] = [];
let propRowLine: number[] = [];
let propColLine: number[] = [];

function propagate(p: Puzzle, grid: Int8Array, seedRows: number[] | null = null, seedCols: number[] | null = null): string {
  if (propRowDirty.length < p.h) propRowDirty = new Array(p.h);
  if (propColDirty.length < p.w) propColDirty = new Array(p.w);
  if (propRowLine.length < p.w) propRowLine = new Array(p.w);
  if (propColLine.length < p.h) propColLine = new Array(p.h);
  for (let y = 0; y < p.h; y++) propRowDirty[y] = false;
  for (let x = 0; x < p.w; x++) propColDirty[x] = false;
  propRowQueue.length = 0;
  propColQueue.length = 0;
  if (seedRows !== null || seedCols !== null) {
    for (const y of seedRows ?? []) {
      if (!propRowDirty[y]) {
        propRowDirty[y] = true;
        propRowQueue.push(y);
      }
    }
    for (const x of seedCols ?? []) {
      if (!propColDirty[x]) {
        propColDirty[x] = true;
        propColQueue.push(x);
      }
    }
  } else {
    for (let y = 0; y < p.h; y++) {
      propRowDirty[y] = true;
      propRowQueue.push(y);
    }
    for (let x = 0; x < p.w; x++) {
      propColDirty[x] = true;
      propColQueue.push(x);
    }
  }
  let guard = 0;
  while (propRowQueue.length > 0 || propColQueue.length > 0) {
    if (++guard > 100000) return 'budget';
    while (propRowQueue.length > 0) {
      const y = propRowQueue.pop() as number;
      propRowDirty[y] = false;
      for (let x = 0; x < p.w; x++) propRowLine[x] = grid[gridIndex(p, x, y)];
      const r = solveLine(p.rows[y], propRowLine, p.w);
      if (r < 0) return 'contradiction';
      for (let k = 0; k < r; k++) {
        const x = newlyFixed[k];
        grid[gridIndex(p, x, y)] = propRowLine[x];
        if (!propColDirty[x]) {
          propColDirty[x] = true;
          propColQueue.push(x);
        }
      }
    }
    while (propColQueue.length > 0) {
      const x = propColQueue.pop() as number;
      propColDirty[x] = false;
      for (let y = 0; y < p.h; y++) propColLine[y] = grid[gridIndex(p, x, y)];
      const r = solveLine(p.cols[x], propColLine, p.h);
      if (r < 0) return 'contradiction';
      for (let k = 0; k < r; k++) {
        const y = newlyFixed[k];
        grid[gridIndex(p, x, y)] = propColLine[y];
        if (!propRowDirty[y]) {
          propRowDirty[y] = true;
          propRowQueue.push(y);
        }
      }
    }
  }
  return countUnknown(grid) === 0 ? 'solved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Belief propagation.
//
// Loopy belief propagation over the row/column factor graph. Each line is
// a factor; a line's message to a cell is the log-odds that the cell is
// filled given the line's clues and the priors the line received from the
// perpendicular lines, with the prior it received from the cell itself
// divided out (so a message never echoes its own input back). Messages
// are damped (a weighted average of old and new) so the iteration is
// stable. After the iterations the belief for a cell is the sigmoid of
// the sum of its row and column messages. Beliefs are computed on the
// all-unknown grid (no known cells are passed in): the few cells the
// exact propagation already fixed are handled by the exact search, and
// folding them into the weighted DP would corrupt it, because a single
// forced cell turns the prefix sums into infinities whose differences
// lose the real log-weights to rounding. The beliefs are only a guide
// for the search, which verifies everything exactly.
//
// The per-line weighted marginals are a log-space DP: for a line with
// clues b and a prior p[j] per cell (the probability the cell is filled),
// la[j] = log p[j] and l1a[j] = log (1 - p[j]); the forward table is the
// log-weight of placing the first i blocks in [0, p) and the backward
// table the log-weight of placing blocks i.. in [p, n). A cell's marginal
// sums, over every block that can cover it, the weight of the blocks
// before it, the block itself and the blocks after it, divided by the
// line's total weight. Priors are clamped away from 0 and 1 so the logs
// stay finite.
// ---------------------------------------------------------------------------

const BP_NEG = -1e100;

function bpClampP(v: number): number {
  if (v < 1e-9) return 1e-9;
  if (v > 1 - 1e-9) return 1 - 1e-9;
  return v;
}

function bpSigmoid(v: number): number {
  if (v >= 0) {
    const z = Math.exp(-v);
    return 1 / (1 + z);
  }
  const z = Math.exp(v);
  return z / (1 + z);
}

function bpLogit(v: number): number {
  const c = bpClampP(v);
  return Math.log(c / (1 - c));
}

function bpClampLogit(v: number): number {
  if (v > 25) return 25;
  if (v < -25) return -25;
  return v;
}

function bpLogAddExp(a: number, b: number): number {
  if (a <= BP_NEG / 2) return b;
  if (b <= BP_NEG / 2) return a;
  if (a < b) {
    const t = a;
    a = b;
    b = t;
  }
  return a + Math.log1p(Math.exp(b - a));
}

// Weighted marginals for one line. `prior[j]` is the probability cell j
// is filled (from the perpendicular lines' messages). Returns a fresh
// Float64Array of length n with the marginal probability of each cell
// being filled under the line's clues, weighted by the priors.
function bpLineMarginals(b: number[], prior: Float64Array, n: number): Float64Array {
  const m = b.length;
  const stride = n + 1;
  const la = new Float64Array(n);
  const l1a = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    la[j] = Math.log(bpClampP(prior[j]));
    l1a[j] = Math.log(1 - bpClampP(prior[j]));
  }
  const prefLa = new Float64Array(n + 1);
  const prefL1a = new Float64Array(n + 1);
  for (let j = 0; j < n; j++) {
    prefLa[j + 1] = prefLa[j] + la[j];
    prefL1a[j + 1] = prefL1a[j] + l1a[j];
  }
  // Forward log-weights: lF[i][p] = log weight of the first i blocks in
  // [0, p). Row 0 is the all-empty prefix.
  const lF = new Float64Array((m + 1) * stride).fill(BP_NEG);
  for (let pp = 0; pp <= n; pp++) lF[pp] = prefL1a[pp];
  for (let i = 1; i <= m; i++) {
    const row = i * stride;
    const prev = (i - 1) * stride;
    for (let pp = 1; pp <= n; pp++) {
      // Cell pp-1 empty, same i blocks.
      let v = lF[row + pp - 1] + l1a[pp - 1];
      // Block i ends at pp: block [ss, pp), ss = pp - b[i-1].
      const ss = pp - b[i - 1];
      if (ss >= 0) {
        let pre = BP_NEG;
        if (i === 1) {
          pre = ss === 0 ? 0 : prefL1a[ss - 1] + l1a[ss - 1];
        } else if (ss > 0) {
          pre = lF[prev + ss - 1] + l1a[ss - 1];
        }
        if (pre > BP_NEG / 2) {
          const term = pre + (prefLa[pp] - prefLa[ss]);
          v = bpLogAddExp(v, term);
        }
      }
      lF[row + pp] = v;
    }
  }
  // Backward log-weights: lG[i][p] = log weight of blocks i..m-1 in
  // [p, n). Row m is the all-empty suffix.
  const lG = new Float64Array((m + 1) * stride).fill(BP_NEG);
  for (let pp = 0; pp <= n; pp++) lG[m * stride + pp] = prefL1a[n] - prefL1a[pp];
  for (let i = m - 1; i >= 0; i--) {
    const row = i * stride;
    const next = (i + 1) * stride;
    for (let pp = n - 1; pp >= 0; pp--) {
      // Cell pp empty, same blocks from i on.
      let v = lG[row + pp + 1] + l1a[pp];
      // Block i starts at pp: block [pp, e), e = pp + b[i].
      const e = pp + b[i];
      if (e <= n) {
        let suf = BP_NEG;
        if (i === m - 1) {
          suf = e === n ? 0 : prefL1a[n] - prefL1a[e + 1] + l1a[e];
        } else if (e < n) {
          suf = lG[next + e + 1] + l1a[e];
        }
        if (suf > BP_NEG / 2) {
          const term = suf + (prefLa[e] - prefLa[pp]);
          v = bpLogAddExp(v, term);
        }
      }
      lG[row + pp] = v;
    }
  }
  const total = lF[m * stride + n];
  const out = new Float64Array(n);
  if (total <= BP_NEG / 2) {
    out.fill(0.5);
    return out;
  }
  // Marginal for cell j: sum over every block that can cover it of the
  // weight of the blocks before it, the block itself and the blocks
  // after it, divided by the line's total weight. A cell no block can
  // cover is never filled in any valid placement, so its marginal is 0
  // (not 0.5); the 0.5 fallback above is only for a line with no valid
  // placement at all, where the marginal is undefined.
  for (let j = 0; j < n; j++) {
    let acc = BP_NEG;
    for (let i = 0; i < m; i++) {
      const len = b[i];
      const sMin = Math.max(0, j - len + 1);
      const sMax = Math.min(j, n - len);
      for (let ss = sMin; ss <= sMax; ss++) {
        const e = ss + len;
        let pre = BP_NEG;
        if (i === 0) {
          pre = ss === 0 ? 0 : prefL1a[ss - 1] + l1a[ss - 1];
        } else if (ss > 0) {
          pre = lF[i * stride + ss - 1] + l1a[ss - 1];
        }
        if (pre <= BP_NEG / 2) continue;
        let suf = BP_NEG;
        if (i === m - 1) {
          suf = e === n ? 0 : prefL1a[n] - prefL1a[e + 1] + l1a[e];
        } else if (e < n) {
          suf = lG[(i + 1) * stride + e + 1] + l1a[e];
        }
        if (suf <= BP_NEG / 2) continue;
        acc = bpLogAddExp(acc, pre + (prefLa[e] - prefLa[ss]) + suf);
      }
    }
    out[j] = acc <= BP_NEG / 2 ? 0 : bpClampP(Math.exp(acc - total));
  }
  return out;
}

// Run belief propagation over the whole grid and return the per-cell
// fill beliefs (a Float64Array of length w*h, row-major). Messages are
// log-odds; each sweep recomputes the row messages from the column
// messages and then the column messages from the row messages, damping
// each update toward the previous value.
function runBeliefPropagation(p: Puzzle): Float64Array {
  const { w, h } = p;
  let rowMsg = new Float64Array(w * h);
  let colMsg = new Float64Array(w * h);
  for (let it = 0; it < BP_ITERS; it++) {
    const newRow = new Float64Array(w * h);
    for (let y = 0; y < h; y++) {
      const prior = new Float64Array(w);
      for (let x = 0; x < w; x++) prior[x] = bpSigmoid(colMsg[y * w + x]);
      const marg = bpLineMarginals(p.rows[y], prior, w);
      for (let x = 0; x < w; x++) {
        newRow[y * w + x] = bpClampLogit(bpLogit(marg[x]) - colMsg[y * w + x]);
      }
    }
    for (let i = 0; i < w * h; i++) rowMsg[i] = rowMsg[i] * BP_DAMP + newRow[i] * (1 - BP_DAMP);
    const newCol = new Float64Array(w * h);
    for (let x = 0; x < w; x++) {
      const prior = new Float64Array(h);
      for (let y = 0; y < h; y++) prior[y] = bpSigmoid(rowMsg[y * w + x]);
      const marg = bpLineMarginals(p.cols[x], prior, h);
      for (let y = 0; y < h; y++) {
        newCol[y * w + x] = bpClampLogit(bpLogit(marg[y]) - rowMsg[y * w + x]);
      }
    }
    for (let i = 0; i < w * h; i++) colMsg[i] = colMsg[i] * BP_DAMP + newCol[i] * (1 - BP_DAMP);
  }
  const belief = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) belief[i] = bpSigmoid(rowMsg[i] + colMsg[i]);
  return belief;
}

// ---------------------------------------------------------------------------
// Search: decimation guided by the beliefs.
//
// Propagate, then branch on the single unknown cell whose belief is most
// extreme (closest to 0 or 1), trying the believed value first and the
// other value on backtrack. A branch fixes exactly one cell, so the
// search narrows by one cell per level instead of gambling on a whole
// line's placement, and the exact propagation after each fix accumulates
// the consequences. When a branch contradicts, the search backtracks and
// tries the other value, so a wrong belief costs a backtrack, not the
// puzzle. Budgets are counted in work (search nodes and DP passes), never
// in wall-clock time.
// ---------------------------------------------------------------------------

interface SearchState {
  nodes: number;
  nodeLimit: number;
  lineLimit: number;
}

function cellSearch(
  p: Puzzle,
  grid: Int8Array,
  belief: Float64Array,
  st: SearchState,
  seedRows: number[] | null = null,
  seedCols: number[] | null = null,
): Int8Array | null {
  if (st.nodes >= st.nodeLimit) return null;
  if (passCount >= st.lineLimit) return null;
  st.nodes++;
  const status = propagate(p, grid, seedRows, seedCols);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  // 'stuck' or 'budget': branch from the current (partially propagated)
  // grid. A 'budget' propagate is not a contradiction, so falling through
  // to branching here is sound.
  if (st.nodes >= st.nodeLimit || passCount >= st.lineLimit) return null;
  // Seeded propagation for the children is valid only when this node
  // reached a fixed point ('stuck'): then only the lines touched by the
  // branch assignment can have gained information. After a 'budget'
  // propagate the children start from a full re-solve instead.
  const seeded = status === 'stuck';

  // The unknown cell whose belief is most extreme. Ties go to the lowest
  // grid index, so the choice is deterministic.
  let bestIdx = -1;
  let bestCert = -1;
  let bestVal = FILLED;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const b = belief[i];
    const cert = Math.abs(b - 0.5);
    if (cert > bestCert) {
      bestCert = cert;
      bestIdx = i;
      bestVal = b >= 0.5 ? FILLED : EMPTY;
    }
  }
  if (bestIdx < 0) return null;
  const order = bestVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    if (st.nodes >= st.nodeLimit || passCount >= st.lineLimit) return null;
    const copy = grid.slice();
    copy[bestIdx] = v;
    const px = bestIdx % p.w;
    const py = (bestIdx - px) / p.w;
    const solved = cellSearch(p, copy, belief, st, seeded ? [py] : null, seeded ? [px] : null);
    if (solved) return solved;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.w * p.h);
  // Root fixed point first: cheap, and it can solve the smallest
  // instances outright.
  propagate(p, grid);
  // Beliefs from the joint row/column structure. They are only a guide:
  // the search verifies every choice exactly and backtracks when one is
  // wrong.
  const belief = runBeliefPropagation(p);
  const st: SearchState = {
    nodes: 0,
    nodeLimit: NODES_PER_PUZZLE,
    lineLimit: Math.min(passCount + PASSES_PER_PUZZLE, MAX_PASSES_TOTAL),
  };
  const solved = cellSearch(p, grid, belief, st);
  if (solved) return solved;
  // Budget exhausted or unsolved: return the propagated partial grid with
  // unknowns left empty (a valid, formatted answer that scores 0 for this
  // instance but keeps it answered).
  const partial = grid.slice();
  propagate(p, partial);
  return partial;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[gridIndex(p, x, y)] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  let w = 0;
  let h = 0;
  try {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    // Read the size up front so the fallback below knows it even when
    // the puzzle itself fails to parse.
    const first = text.split('\n')[0].trim().split(/\s+/).map(Number);
    if (Number.isFinite(first[0]) && Number.isFinite(first[1]) && first[0] > 0 && first[1] > 0 && first[0] <= 1000 && first[1] <= 1000) {
      w = first[0];
      h = first[1];
    }
    const puzzle = parsePuzzle(text);
    const grid = solvePuzzle(puzzle);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  } catch {
    // One bad instance must not kill the whole set: write an all-empty
    // grid (format-valid, scores 0 for this instance) and continue.
    if (w > 0 && h > 0) {
      try {
        mkdirSync(join(O, id), { recursive: true });
        writeFileSync(join(O, id, 'solution.txt'), ('.'.repeat(w) + '\n').repeat(h));
      } catch {
        // Give up on this instance only; the run continues.
      }
    }
  }
}
