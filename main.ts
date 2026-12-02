// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving by dynamic programming (for every line, the
// set of placements consistent with the cells known so far; a cell forced in
// every placement is fixed), propagated to a fixed point over rows and
// columns, then deterministic backtracking search. The search branches on
// the candidate line with the FEWEST consistent placements (counted, not
// guessed from the unknown-cell count), enumerating a whole line's
// placements when there are few (<= 16), and otherwise binary-branching on
// the single cell whose fill marginal is most skewed. All budgets are
// counted in work units (DP passes), never in wall-clock time, and there
// is no randomness, so two executions produce byte-identical output.
//
// Entry point: node /bot/main.ts  (Node 22, erasable TypeScript only).
// Reads  /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR) and writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one '#' / '.' grid
// per instance, exactly the puzzle's width per row.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, counted in DP passes: one forward or backward DP pass over
// one row or column is one unit. Every DP pass increments the counter,
// including the passes inside placement counting and marginal computation,
// so the budget reflects the real work. Deterministic: the same puzzle
// always spends the same work, so the answer never depends on machine
// speed or the clock.
//
// The caps are sized from the practice set: a failing large puzzle burns
// its whole per-puzzle cap, so the per-puzzle cap is the main wall-clock
// control (five failing puzzles at the cap plus the solved ones must stay
// well inside the 60 s wall; the global cap is a backstop).
const MAX_DP_PASSES_TOTAL = 800000;

let lineSolves = 0;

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
// Line solving by DP.
//
// For a line of length n with block clues b[0..m-1] and known cells
// (UNKNOWN / FILLED / EMPTY):
//   - forwardCounts C[i][p] = number of ways to place the first i blocks
//     inside cells [0, p);
//   - backwardCounts D[i][p] = number of ways to place blocks i..m-1
//     inside cells [p, n).
// Reachability is C[i][p] > 0 (the old F table) and D[i][p] > 0 (the old
// G table), so one pair of recurrences serves line solving, placement
// counting and marginals alike; a fix in one place applies everywhere.
// A cell can be filled when some block covers it in a placement the
// tables allow; it can be empty when some split of the blocks around it
// is allowed. A cell with exactly one possibility is forced.
// ---------------------------------------------------------------------------

// Scratch tables, reused across calls (single-threaded, never re-entrant).
let F: boolean[] = [];
let G: boolean[] = [];
let filledPref: number[] = [];
let emptyPref: number[] = [];
let canFill: boolean[] = [];
let canEmpty: boolean[] = [];
let fwdScratch: number[] = [];
let bwdScratch: number[] = [];
let margP: number[] = [];
// Positions solveLine fixed in the line it just solved (first `fixed`
// entries are valid). Lets propagate find changed cells without copying.
let changedIdx: number[] = [];

function ensureScratch(m: number, n: number): void {
  const need = (m + 1) * (n + 1);
  if (F.length < need) {
    F = new Array(need);
    G = new Array(need);
  }
  if (filledPref.length < n + 1) {
    filledPref = new Array(n + 1);
    emptyPref = new Array(n + 1);
  }
  if (canFill.length < n) {
    canFill = new Array(n);
    canEmpty = new Array(n);
  }
}

function ensureCountScratch(m: number, n: number): void {
  const need = (m + 1) * (n + 1);
  if (fwdScratch.length < need) fwdScratch = new Array(need);
  if (bwdScratch.length < need) bwdScratch = new Array(need);
}

function setPrefixSums(line: number[], n: number): void {
  if (filledPref.length < n + 1) {
    filledPref = new Array(n + 1);
    emptyPref = new Array(n + 1);
  }
  filledPref[0] = 0;
  emptyPref[0] = 0;
  for (let j = 0; j < n; j++) {
    filledPref[j + 1] = filledPref[j] + (line[j] === FILLED ? 1 : 0);
    emptyPref[j + 1] = emptyPref[j] + (line[j] === EMPTY ? 1 : 0);
  }
}

// Forward DP counts (one DP pass, one work unit). `cap` caps the counts
// at cap + 1 (cap <= 0 means uncapped). Requires the prefix sums for the
// line (setPrefixSums). The returned array is scratch: it stays valid
// only until the next forwardCounts call.
function forwardCounts(b: number[], line: number[], n: number, cap: number): number[] {
  lineSolves++;
  const m = b.length;
  const stride = n + 1;
  ensureCountScratch(m, n);
  const C = fwdScratch;
  for (let p = 0; p <= n; p++) C[p] = filledPref[p] === 0 ? 1 : 0;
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
// backwardCounts call.
function backwardCounts(b: number[], line: number[], n: number, cap: number): number[] {
  lineSolves++;
  const m = b.length;
  const stride = n + 1;
  ensureCountScratch(m, n);
  const D = bwdScratch;
  for (let p = 0; p <= n; p++) D[m * stride + p] = filledPref[n] - filledPref[p] === 0 ? 1 : 0;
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

// Fill the F/G reachability tables for one line from the shared counting
// DP (cap 1: only zero vs non-zero matters). `line` holds
// UNKNOWN/FILLED/EMPTY per cell. Returns false when no placement is
// consistent (contradiction).
function buildTables(b: number[], line: number[], n: number): boolean {
  const m = b.length;
  const stride = n + 1;
  ensureScratch(m, n);
  setPrefixSums(line, n);
  const C = forwardCounts(b, line, n, 1);
  const D = backwardCounts(b, line, n, 1);
  const need = (m + 1) * stride;
  for (let k = 0; k < need; k++) {
    F[k] = C[k] > 0;
    G[k] = D[k] > 0;
  }
  return F[m * stride + n];
}

// Solve one line in place. `line` is a view of the grid (a copied array for
// rows, a gathered array for columns; the caller writes results back).
// Returns -1 on contradiction, else the number of cells newly fixed.
function solveLine(b: number[], line: number[], n: number): number {
  if (!buildTables(b, line, n)) return -1;
  const m = b.length;
  const stride = n + 1;
  for (let j = 0; j < n; j++) {
    canFill[j] = false;
    canEmpty[j] = false;
  }
  // Cells that can be filled: every block start allowed by prefix/suffix.
  for (let i = 0; i < m; i++) {
    for (let s = 0; s + b[i] <= n; s++) {
      if (emptyPref[s + b[i]] - emptyPref[s] !== 0) continue;
      // Prefix: first i blocks before s, with a separator cell.
      let pre = false;
      if (i === 0) pre = filledPref[s] === 0;
      else if (s > 0 && F[i * stride + s - 1] && line[s - 1] !== FILLED) pre = true;
      if (!pre) continue;
      // Suffix: remaining blocks after this one, with a separator cell.
      const e = s + b[i];
      let suf = false;
      if (i === m - 1) suf = filledPref[n] - filledPref[e] === 0;
      else if (e < n && line[e] !== FILLED && G[(i + 1) * stride + e + 1]) suf = true;
      if (!suf) continue;
      for (let j = s; j < e; j++) canFill[j] = true;
    }
  }
  // Cells that can be empty: some split of the blocks around the cell.
  for (let j = 0; j < n; j++) {
    for (let i = 0; i <= m; i++) {
      if (F[i * stride + j] && G[i * stride + j + 1]) {
        canEmpty[j] = true;
        break;
      }
    }
  }
  let fixed = 0;
  if (changedIdx.length < n) changedIdx = new Array(n);
  for (let j = 0; j < n; j++) {
    if (line[j] !== UNKNOWN) continue;
    if (canFill[j] && !canEmpty[j]) {
      line[j] = FILLED;
      changedIdx[fixed++] = j;
    } else if (canEmpty[j] && !canFill[j]) {
      line[j] = EMPTY;
      changedIdx[fixed++] = j;
    } else if (!canFill[j] && !canEmpty[j]) {
      return -1;
    }
  }
  return fixed;
}

// Count the consistent placements of a line, capped at `cap` (a return of
// cap + 1 means "more than cap"). Uses the shared counting DP; cost is
// one extra DP pass on top of the tables.
function countPlacements(b: number[], line: number[], n: number, cap: number): number {
  if (!buildTables(b, line, n)) return 0;
  const m = b.length;
  const stride = n + 1;
  const C = forwardCounts(b, line, n, cap);
  return C[m * stride + n];
}

// Per-cell fill marginals for one line: P(cell j filled) over the uniform
// distribution on the line's consistent placements, computed by float
// counting DP (no enumeration, so it works when the placement count is
// astronomically large). Known cells get 1 (filled) or 0 (empty).
// Returns the scratch margP (length n). Costs two DP passes, both counted
// against the work budget.
function lineMarginals(b: number[], line: number[], n: number): number[] {
  const m = b.length;
  const stride = n + 1;
  if (margP.length < n) margP = new Array(n);
  setPrefixSums(line, n);
  const C = forwardCounts(b, line, n, 0);
  const total = C[m * stride + n];
  if (total <= 0) {
    for (let j = 0; j < n; j++) margP[j] = 0.5;
    return margP;
  }
  const D = backwardCounts(b, line, n, 0);
  for (let j = 0; j < n; j++) margP[j] = 0;
  // For each block start, add prefix x suffix to every cell it covers.
  for (let i = 0; i < m; i++) {
    for (let s = 0; s + b[i] <= n; s++) {
      if (emptyPref[s + b[i]] - emptyPref[s] !== 0) continue;
      let pre = 0;
      if (i === 0) pre = filledPref[s] === 0 ? 1 : 0;
      else if (s > 0 && line[s - 1] !== FILLED) pre = C[i * stride + s - 1];
      if (pre === 0) continue;
      const e = s + b[i];
      let suf = 0;
      if (i === m - 1) suf = filledPref[n] - filledPref[e] === 0 ? 1 : 0;
      else if (e < n && line[e] !== FILLED) suf = D[(i + 1) * stride + e + 1];
      if (suf === 0) continue;
      const ways = (pre * suf) / total;
      for (let j = s; j < e; j++) margP[j] += ways;
    }
  }
  for (let j = 0; j < n; j++) {
    if (line[j] === FILLED) margP[j] = 1;
    else if (line[j] === EMPTY) margP[j] = 0;
    else if (margP[j] < 0) margP[j] = 0;
    else if (margP[j] > 1) margP[j] = 1;
  }
  return margP;
}

// Enumerate every consistent placement of a line (call only when the count
// is small). Each placement is a full line of FILLED/EMPTY values.
function enumeratePlacements(b: number[], line: number[], n: number): number[][] {
  const m = b.length;
  const stride = n + 1;
  buildTables(b, line, n);
  const out: number[][] = [];
  const cur: number[] = new Array(n).fill(EMPTY);
  const place = (i: number, minPos: number): void => {
    if (i === m) {
      // minPos is one past the last block plus its separator; it can be
      // n+1 when the last block ends exactly at the line's end, in which
      // case no cells remain to check.
      if (minPos > n || filledPref[n] - filledPref[minPos] === 0) out.push(cur.slice());
      return;
    }
    // Minimum length the remaining blocks need from position minPos.
    let need = 0;
    for (let k = i; k < m; k++) need += b[k];
    need += m - 1 - i;
    for (let s = minPos; s + need <= n; s++) {
      if (emptyPref[s + b[i]] - emptyPref[s] !== 0) continue;
      let pre = false;
      if (i === 0) pre = filledPref[s] === 0;
      else if (s > 0 && F[i * stride + s - 1] && line[s - 1] !== FILLED) pre = true;
      if (!pre) continue;
      const e = s + b[i];
      let suf = false;
      if (i === m - 1) suf = filledPref[n] - filledPref[e] === 0;
      else if (e < n && line[e] !== FILLED && G[(i + 1) * stride + e + 1]) suf = true;
      if (!suf) continue;
      for (let j = s; j < e; j++) cur[j] = FILLED;
      place(i + 1, e + 1);
      for (let j = s; j < e; j++) cur[j] = EMPTY;
    }
  };
  place(0, 0);
  return out;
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
        const x = changedIdx[k];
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
        const y = changedIdx[k];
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
// Search: propagate, then branch on the line with the fewest placements.
// ---------------------------------------------------------------------------

const ENUM_LIMIT = 512;
const PLACEMENT_BRANCH_MAX = 16;
const BRANCH_CANDIDATES = 6;

interface BranchLine {
  isRow: boolean;
  idx: number;
  line: number[];
  clues: number[];
  n: number;
  unknown: number;
}

// Gather the k lines with the fewest unknown cells, ordered by fewest
// unknowns, then rows before columns, then lowest index (deterministic).
// One pass over the grid; the result is reused by both the placement
// counting and the binary-branch cell pick, so the grid is not re-scanned
// per branch decision.
function gatherCandidates(p: Puzzle, grid: Int8Array, k: number): BranchLine[] {
  const rowU: number[] = new Array(p.h);
  const colU: number[] = new Array(p.w);
  for (let y = 0; y < p.h; y++) {
    let u = 0;
    for (let x = 0; x < p.w; x++) if (grid[gridIndex(p, x, y)] === UNKNOWN) u++;
    rowU[y] = u;
  }
  for (let x = 0; x < p.w; x++) {
    let u = 0;
    for (let y = 0; y < p.h; y++) if (grid[gridIndex(p, x, y)] === UNKNOWN) u++;
    colU[x] = u;
  }
  const picks: { isRow: boolean; idx: number; unknown: number }[] = [];
  const consider = (isRow: boolean, idx: number, u: number): void => {
    if (u === 0) return;
    const rec = { isRow, idx, unknown: u };
    let at = picks.length;
    while (at > 0) {
      const prev = picks[at - 1];
      if (prev.unknown < u) break;
      if (prev.unknown === u) {
        if (prev.isRow && !isRow) break;
        if (!prev.isRow && isRow) {
          at--;
          continue;
        }
        break;
      }
      at--;
    }
    picks.splice(at, 0, rec);
    if (picks.length > k) picks.pop();
  };
  for (let y = 0; y < p.h; y++) consider(true, y, rowU[y]);
  for (let x = 0; x < p.w; x++) consider(false, x, colU[x]);
  return picks.map((rec) => {
    if (rec.isRow) {
      const line: number[] = new Array(p.w);
      for (let x = 0; x < p.w; x++) line[x] = grid[gridIndex(p, x, rec.idx)];
      return { isRow: true, idx: rec.idx, line, clues: p.rows[rec.idx], n: p.w, unknown: rec.unknown };
    }
    const line: number[] = new Array(p.h);
    for (let y = 0; y < p.h; y++) line[y] = grid[gridIndex(p, rec.idx, y)];
    return { isRow: false, idx: rec.idx, line, clues: p.cols[rec.idx], n: p.h, unknown: rec.unknown };
  });
}

function setLine(p: Puzzle, grid: Int8Array, br: BranchLine, pl: number[]): void {
  if (br.isRow) {
    for (let x = 0; x < p.w; x++) grid[gridIndex(p, x, br.idx)] = pl[x];
  } else {
    for (let y = 0; y < p.h; y++) grid[gridIndex(p, br.idx, y)] = pl[y];
  }
}

// Pick the binary-branch cell from the gathered candidate lines: take the
// unknown cell whose fill marginal is most skewed (closest to 0 or 1) and
// try its likely value first. Returns the grid index and the value to try
// first, or null when nothing is unknown. Perpendicular marginals are
// cached per distinct line within this call, since several top cells can
// share one.
function pickBranchCell(p: Puzzle, grid: Int8Array, cands: BranchLine[]): { index: number; value: number } | null {
  let bestSkew = -1;
  let best: { index: number; value: number } | null = null;
  // Top cells by line-marginal skew, to refine with the perpendicular
  // line's marginal (log-odds sum, one belief-propagation step).
  const top: { index: number; x: number; y: number; isRow: boolean; p: number }[] = [];
  for (const br of cands) {
    const marg = lineMarginals(br.clues, br.line, br.n);
    for (let j = 0; j < br.n; j++) {
      if (br.line[j] !== UNKNOWN) continue;
      const skew = Math.abs(marg[j] - 0.5);
      const cx = br.isRow ? j : br.idx;
      const cy = br.isRow ? br.idx : j;
      if (skew > bestSkew) {
        bestSkew = skew;
        best = { index: gridIndex(p, cx, cy), value: marg[j] >= 0.5 ? FILLED : EMPTY };
      }
      const rec = { index: gridIndex(p, cx, cy), x: cx, y: cy, isRow: br.isRow, p: marg[j] };
      let at = top.length;
      while (at > 0 && Math.abs(top[at - 1].p - 0.5) < skew) at--;
      top.splice(at, 0, rec);
      if (top.length > 12) top.pop();
    }
  }
  // Refine the top cells with the perpendicular line's marginal.
  const clamp = (v: number): number => (v < 1e-6 ? 1e-6 : v > 1 - 1e-6 ? 1 - 1e-6 : v);
  const logit = (v: number): number => Math.log(clamp(v) / (1 - clamp(v)));
  const perpCache = new Map<string, number[]>();
  const perpMarg = (isRow: boolean, idx: number): number[] => {
    const key = (isRow ? 'r' : 'c') + idx;
    let arr = perpCache.get(key);
    if (!arr) {
      if (isRow) {
        const rowLine: number[] = new Array(p.w);
        for (let x = 0; x < p.w; x++) rowLine[x] = grid[gridIndex(p, x, idx)];
        arr = lineMarginals(p.rows[idx], rowLine, p.w).slice();
      } else {
        const colLine: number[] = new Array(p.h);
        for (let y = 0; y < p.h; y++) colLine[y] = grid[gridIndex(p, idx, y)];
        arr = lineMarginals(p.cols[idx], colLine, p.h).slice();
      }
      perpCache.set(key, arr);
    }
    return arr;
  };
  let bestCombined = -1;
  let bestPick: { index: number; value: number } | null = null;
  for (const t of top) {
    // The line perpendicular to the candidate's line through (t.x, t.y):
    // a column when the candidate came from a row, a row otherwise.
    const perp = t.isRow ? perpMarg(false, t.x) : perpMarg(true, t.y);
    const perpP = t.isRow ? perp[t.y] : perp[t.x];
    const combined = 1 / (1 + Math.exp(-(logit(t.p) + logit(perpP))));
    const skew = Math.abs(combined - 0.5);
    if (skew > bestCombined) {
      bestCombined = skew;
      bestPick = { index: t.index, value: combined >= 0.5 ? FILLED : EMPTY };
    }
  }
  if (bestPick) return bestPick;
  if (best) return best;
  // No marginal information at all: first unknown cell, filled first.
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { index: i, value: FILLED };
  }
  return null;
}

interface SearchState {
  nodes: number;
  nodeLimit: number;
  lineLimit: number;
}

function search(
  p: Puzzle,
  grid: Int8Array,
  st: SearchState,
  seedRows: number[] | null = null,
  seedCols: number[] | null = null,
): Int8Array | null {
  if (st.nodes >= st.nodeLimit) return null;
  if (lineSolves >= st.lineLimit) return null;
  st.nodes++;
  const status = propagate(p, grid, seedRows, seedCols);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  // 'stuck' or 'budget': branch from the current (partially propagated)
  // grid. A 'budget' propagate is not a contradiction, so falling through
  // to branching here is sound.
  if (st.nodes >= st.nodeLimit || lineSolves >= st.lineLimit) return null;
  // Seeded propagation for the children is valid only when this node
  // reached a fixed point ('stuck'): then only the lines touched by the
  // branch assignment can have gained information. After a 'budget'
  // propagate the children start from a full re-solve instead.
  const seeded = status === 'stuck';

  // Branch on the candidate line with the fewest consistent placements.
  // Candidates arrive ordered by fewest unknowns, rows first, lowest
  // index, so ties on the count keep that order (strict < below).
  const cands = gatherCandidates(p, grid, BRANCH_CANDIDATES);
  if (cands.length === 0) return null;
  let best: BranchLine | null = null;
  let bestCount = Infinity;
  for (const br of cands) {
    const c = countPlacements(br.clues, br.line, br.n, ENUM_LIMIT);
    if (c < bestCount) {
      best = br;
      bestCount = c;
    }
    if (bestCount === 0) break;
  }
  if (!best || bestCount === 0) return null;

  if (bestCount <= PLACEMENT_BRANCH_MAX) {
    // Few placements: branch on each whole-line placement, in order.
    // (A count of 1 is a single forced placement, not a dead end.)
    const placements = enumeratePlacements(best.clues, best.line, best.n);
    for (const pl of placements) {
      if (st.nodes >= st.nodeLimit || lineSolves >= st.lineLimit) return null;
      const copy = grid.slice();
      // The lines the branch touches are the perpendicular lines through
      // the cells it changes; the branch line itself is fully set.
      let childRows: number[] | null = null;
      let childCols: number[] | null = null;
      if (seeded) {
        if (best.isRow) {
          childCols = [];
          for (let x = 0; x < p.w; x++) if (copy[gridIndex(p, x, best.idx)] !== pl[x]) childCols.push(x);
        } else {
          childRows = [];
          for (let y = 0; y < p.h; y++) if (copy[gridIndex(p, best.idx, y)] !== pl[y]) childRows.push(y);
        }
      }
      setLine(p, copy, best, pl);
      const solved = search(p, copy, st, childRows, childCols);
      if (solved) return solved;
    }
    return null;
  }

  // Many placements: binary-branch on the cell whose fill marginal is
  // most skewed, trying its likely value first.
  const pick = pickBranchCell(p, grid, cands);
  if (!pick) return null;
  const order = pick.value === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    if (st.nodes >= st.nodeLimit || lineSolves >= st.lineLimit) return null;
    const copy = grid.slice();
    copy[pick.index] = v;
    const px = pick.index % p.w;
    const py = (pick.index - px) / p.w;
    const solved = search(p, copy, st, seeded ? [py] : null, seeded ? [px] : null);
    if (solved) return solved;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.w * p.h);
  const cells = p.w * p.h;
  // Budgets, counted in work (search nodes and DP passes), never in
  // wall-clock time, so the answer never depends on machine speed. The
  // DP-pass budget is the real wall-clock guard: one cap per puzzle
  // so no single puzzle can starve the rest of the set, plus a global
  // cap for the whole run.
  const perPuzzleNodes = Math.min(3000, Math.max(500, Math.floor(cells / 2)));
  const perPuzzlePasses = 120000;
  const st: SearchState = {
    nodes: 0,
    nodeLimit: perPuzzleNodes,
    lineLimit: Math.min(lineSolves + perPuzzlePasses, MAX_DP_PASSES_TOTAL),
  };
  const solved = search(p, grid, st);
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
