// Nonogram solver (original code, written for this entry).
//
// Pipeline per puzzle:
//   1. exact line solving: a forward/backward dynamic program over the
//      placements of a clue's blocks marks every cell that has the same
//      value in all consistent placements of that line;
//   2. propagation of those forced cells through a dirty row/column queue
//      until a fixed point is reached;
//   3. probing: whole line placements, then single cells, are tried on
//      copies of the grid; a trial that contradicts kills the alternative,
//      and cells on which all surviving trials agree become forced;
//   4. depth-first search over whatever probing leaves undecided,
//      branching on the line with the fewest consistent placements.
//
// Everything is budgeted by propagate-call counts, never by the wall
// clock, and nothing is random, so two runs write identical bytes.
//
// Usage: node main.ts — reads /input (or $MAKEFUN_INPUT_DIR), writes one
// solution.txt per instance under /output (or $MAKEFUN_OUTPUT_DIR).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- search tunables ----
const PLACE_CAP = 32;    // branch over placements only at or below this count
const PROBE_CAP = 32;    // probe a line only at or below this placement count
const COUNT_CAP = 64;    // counting stops at cap+1 ("many")
const PROBE_LINES = 6;   // candidate lines probed per settle round
const PROBE_TRIALS = 48; // line-probe trials allowed per settle round
const CELL_TRIALS = 800; // cell-probe trials allowed per settle round

// ---- work budgets, in propagate calls ----
// A whole set shares GLOBAL_WORK, spent in instance order, so the run is
// bounded whatever the draw: small puzzles finish in a few calls, one
// hard medium (a drawn 40-50 puzzle once needed ~119k) fits under its
// cap, and the 60-70 tier only ever gets a token share, because no
// wall-feasible budget solved one on three drawn sets.
const GLOBAL_WORK = 150000;
function nodeBudget(cells) {
  if (cells <= 700) return 20000;
  if (cells <= 2600) return 130000;
  return 20000;
}

// ---- input ----
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---- exact line solver ----
// cells: Int8Array of length L (UNKNOWN/FILLED/EMPTY). clue: block sizes.
// out: per-cell forced value (UNKNOWN when both values occur). Returns
// false when no placement of the clue is consistent with cells.
// All scratch space comes from tmp and is shared between calls, so the
// table boundary cells the recurrences skip are reset explicitly.
function solveLine(cells, clue, out, tmp) {
  const L = cells.length;
  const k = clue.length;
  const PF = tmp.prefF;
  const PE = tmp.prefE;
  PF[0] = 0; PE[0] = 0;
  for (let i = 0; i < L; i++) {
    PF[i + 1] = PF[i] + (cells[i] === FILLED ? 1 : 0);
    PE[i + 1] = PE[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const W1 = L + 1;
  const FW = tmp.fwd; // (k+1) rows of width W1
  const W2 = L + 2;
  const BW = tmp.bwd; // (k+1) rows of width W2
  for (let j = 1; j <= k; j++) FW[j * W1] = 0;
  for (let j = 0; j < k; j++) { BW[j * W2 + L] = 0; BW[j * W2 + L + 1] = 0; }
  for (let i = 0; i <= L; i++) FW[i] = PF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (cells[i - 1] !== FILLED && FW[base + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && PE[i] - PE[s] === 0) {
          if (j === 1) ok = FW[s] ? 1 : 0;
          else if (s >= 1 && cells[s - 1] !== FILLED && FW[prev + s - 1]) ok = 1;
        }
      }
      FW[base + i] = ok;
    }
  }
  if (!FW[k * W1 + L]) return false;
  for (let i = 0; i <= L; i++) BW[k * W2 + i] = PF[L] - PF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && BW[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && PE[e] - PE[i] === 0) {
          if (j === k - 1) ok = BW[k * W2 + e] ? 1 : 0;
          else if (e < L && cells[e] !== FILLED && BW[next + e + 1]) ok = 1;
        }
      }
      BW[base + i] = ok;
    }
  }
  // A cell can stay empty iff some split point j has FW[j][c] and
  // BW[j][c+1]. It can be filled iff some block start s <= c < s+len is
  // valid; valid starts are accumulated with a difference array so the
  // whole pass stays O(k*L).
  const FM = tmp.fillMark;
  const CE = tmp.canEmpty;
  for (let i = 0; i <= L; i++) FM[i] = 0;
  for (let c = 0; c < L; c++) CE[c] = 0;
  for (let j = 0; j <= k; j++) {
    const fb = j * W1;
    const bb = j * W2;
    for (let c = 0; c < L; c++) {
      if (FW[fb + c] && BW[bb + c + 1]) CE[c] = 1;
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (PE[s + len] - PE[s] !== 0) continue;
      const left = j === 0 ? FW[s] : (s >= 1 && cells[s - 1] !== FILLED && FW[j * W1 + s - 1]);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? BW[k * W2 + e] : (e < L && cells[e] !== FILLED && BW[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      FM[s]++;
      FM[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += FM[c];
    if (cells[c] === FILLED) { out[c] = FILLED; continue; }
    if (cells[c] === EMPTY) { out[c] = EMPTY; continue; }
    const f = run > 0 ? 1 : 0;
    const e = CE[c];
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- placement counting ----
// Number of placements of clue on cells consistent with the fixed cells,
// counted by DP and capped at cap+1.
function countPlacements(cells, clue, cap, tmp) {
  const L = cells.length;
  const k = clue.length;
  const PF = tmp.prefF;
  const PE = tmp.prefE;
  PF[0] = 0; PE[0] = 0;
  for (let i = 0; i < L; i++) {
    PF[i + 1] = PF[i] + (cells[i] === FILLED ? 1 : 0);
    PE[i + 1] = PE[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const W = L + 1;
  const ways = tmp.ways; // (k+1) rows of width W
  for (let j = 1; j <= k; j++) ways[j * W] = 0;
  for (let i = 0; i <= L; i++) ways[i] = PF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = (cells[i - 1] !== FILLED ? ways[base + i - 1] : 0);
      const s = i - len;
      if (s >= 0 && PE[i] - PE[s] === 0) {
        let add = 0;
        if (j === 1) add = ways[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) add = ways[prev + s - 1];
        v += add;
      }
      ways[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return ways[k * W + L];
}

// ---- placement enumeration ----
// Every consistent placement, as a list of [start, len] per block. Only
// called when the count is known to be small. A placement is consistent
// when no block covers an EMPTY cell and no FILLED cell is left in a gap
// (the separators between blocks count as gaps).
function enumPlacements(cells, clue, out) {
  const L = cells.length;
  const k = clue.length;
  const prefF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
  const noF = (a, b) => prefF[b] - prefF[a] === 0;
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j];
  const cur = new Array(k);
  const rec = (j, pos) => {
    if (j > 0 && cells[pos - 1] === FILLED) return;
    if (j === k) {
      if (pos > L || noF(pos, L)) out.push(cur.map(([s, l]) => [s, l]));
      return;
    }
    if (pos + suf[j] + (k - j - 1) > L) return;
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noF(pos, s)) break;
      let okSpan = true;
      for (let t = s; t < s + len; t++) if (cells[t] === EMPTY) { okSpan = false; break; }
      if (!okSpan) continue;
      cur[j] = [s, len];
      rec(j + 1, s + len + 1);
    }
  };
  rec(0, 0);
  return out;
}

// Does a completely decided line spell out exactly its clue?
function lineMatches(cells, clue) {
  let j = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
      run = 0;
    }
  }
  if (run > 0) {
    if (j >= clue.length || clue[j] !== run) return false;
    j++;
  }
  return j === clue.length;
}

// ---- solver state: scratch buffers sized once per puzzle ----
function makeSolver(puzzle) {
  const { width: W, height: H } = puzzle;
  const maxL = Math.max(W, H);
  const maxK = Math.max(
    ...puzzle.rows.map((c) => c.length),
    ...puzzle.cols.map((c) => c.length),
  ) + 1;
  const tmp = {
    prefF: new Int32Array(maxL + 1),
    prefE: new Int32Array(maxL + 1),
    fwd: new Uint8Array(maxK * (maxL + 1)),
    bwd: new Uint8Array(maxK * (maxL + 2)),
    ways: new Int32Array(maxK * (maxL + 1)),
    fillMark: new Int32Array(maxL + 1),
    canEmpty: new Uint8Array(maxL),
  };
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  return { puzzle, W, H, tmp, rowBuf, rowOut, colBuf, colOut };
}

// Run line solving over the dirty lines until nothing changes. The
// dirty flags are consumed. Returns 'solved', 'stuck' or
// 'contradiction'; grid is updated in place.
function propagate(S, grid, rowDirty, colDirty, rowQ, colQ) {
  const { puzzle, W, H, tmp, rowBuf, rowOut, colBuf, colOut } = S;
  rowQ.length = 0;
  colQ.length = 0;
  for (let y = 0; y < H; y++) if (rowDirty[y]) rowQ.push(y);
  for (let x = 0; x < W; x++) if (colDirty[x]) colQ.push(x);
  while (rowQ.length || colQ.length) {
    while (rowQ.length) {
      const y = rowQ.pop();
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(rowBuf, puzzle.rows[y])) return 'contradiction';
        continue;
      }
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut, tmp)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          if (!colDirty[x]) { colDirty[x] = 1; colQ.push(x); }
        }
      }
    }
    while (colQ.length) {
      const x = colQ.pop();
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(colBuf, puzzle.cols[x])) return 'contradiction';
        continue;
      }
      if (!solveLine(colBuf, puzzle.cols[x], colOut, tmp)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          if (!rowDirty[y]) { rowDirty[y] = 1; rowQ.push(y); }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// The row or column with the fewest undecided cells (at least one).
function pickBranchLine(S, grid) {
  const { W, H } = S;
  let best = null;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = x; }
    if (n > 0 && n < bestN) { bestN = n; best = { isRow: true, index: y, unknowns: n, first }; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y; }
    if (n > 0 && n < bestN) { bestN = n; best = { isRow: false, index: x, unknowns: n, first }; }
  }
  return best;
}

function solvePuzzle(puzzle, budget) {
  const S = makeSolver(puzzle);
  const { W, H } = S;
  const start = new Int8Array(W * H);
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const rowQ = [];
  const colQ = [];
  let work = 0;
  let nodes = 0;
  let exhausted = false;
  const bump = () => {
    if (++work > budget) { exhausted = true; return true; }
    return false;
  };

  // Stamp one placement of a line onto grid and dirty the crossing lines.
  const applyPlacement = (grid, isRow, index, pl) => {
    if (isRow) {
      for (let x = 0; x < W; x++) {
        if (grid[index * W + x] !== EMPTY) { grid[index * W + x] = EMPTY; colDirty[x] = 1; }
      }
      for (const [s, len] of pl) {
        for (let x = s; x < s + len; x++) {
          if (grid[index * W + x] !== FILLED) { grid[index * W + x] = FILLED; colDirty[x] = 1; }
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + index] !== EMPTY) { grid[y * W + index] = EMPTY; rowDirty[y] = 1; }
      }
      for (const [s, len] of pl) {
        for (let y = s; y < s + len; y++) {
          if (grid[y * W + index] !== FILLED) { grid[y * W + index] = FILLED; rowDirty[y] = 1; }
        }
      }
    }
  };

  // The PROBE_LINES most constrained lines (fewest unknowns first), each
  // annotated with its placement count and, when small enough, the
  // placements themselves; re-sorted by count so the tightest line leads.
  const lineCandidates = (grid) => {
    const cands = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: true, index: y, unknowns: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: false, index: x, unknowns: n });
    }
    cands.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? 0 : a.isRow ? -1 : 1) || a.index - b.index);
    const top = cands.slice(0, PROBE_LINES);
    for (const c of top) {
      const L = c.isRow ? W : H;
      const clue = c.isRow ? puzzle.rows[c.index] : puzzle.cols[c.index];
      const line = new Int8Array(L);
      if (c.isRow) for (let x = 0; x < W; x++) line[x] = grid[c.index * W + x];
      else for (let y = 0; y < H; y++) line[y] = grid[y * W + c.index];
      c.count = countPlacements(line, clue, COUNT_CAP, S.tmp);
      c.placements = null;
      if (c.count >= 2 && c.count <= PROBE_CAP) {
        c.placements = [];
        enumPlacements(line, clue, c.placements);
      }
    }
    top.sort((a, b) => a.count - b.count || a.unknowns - b.unknowns);
    return top;
  };

  // Probe one line: propagate every placement on a copy. One survivor is
  // adopted outright; several survivors force the cells they agree on;
  // none means this grid is impossible. trials caps the whole round.
  const probeLine = (grid, cand, trials) => {
    const { isRow, index, placements } = cand;
    const survivors = [];
    for (const pl of placements) {
      if (++trials.n > PROBE_TRIALS) return { status: 'stuck', survivors: survivors.length ? survivors : null, capped: true };
      if (bump()) return { status: 'exhausted' };
      const g = grid.slice();
      applyPlacement(g, isRow, index, pl);
      const st = propagate(S, g, rowDirty, colDirty, rowQ, colQ);
      if (st === 'solved') { grid.set(g); return { status: 'solved' }; }
      if (st === 'stuck') survivors.push(g);
      rowDirty.fill(0);
      colDirty.fill(0);
    }
    if (survivors.length === 0) return { status: 'contradiction' };
    if (survivors.length === 1) {
      grid.set(survivors[0]);
      return { status: 'progress' };
    }
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0][i];
      if (v === UNKNOWN) continue;
      let all = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s][i] !== v) { all = false; break; }
      }
      if (all) {
        grid[i] = v;
        changed = true;
        rowDirty[(i / W) | 0] = 1;
        colDirty[i % W] = 1;
      }
    }
    if (changed) return { status: 'progress' };
    return { status: 'stuck', survivors };
  };

  // Copy src into grid, dirtying the lines of every changed cell.
  const adopt = (grid, src) => {
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== src[i]) {
        grid[i] = src[i];
        rowDirty[(i / W) | 0] = 1;
        colDirty[i % W] = 1;
      }
    }
  };

  let settleCalls = 0;
  // Cell probing, the step that collapses the medium puzzles: each
  // undecided cell is set both ways on copies and propagated. One way
  // contradicting forces the other way's whole grid; both ways surviving
  // still forces the cells the two grids agree on. The scan starts at a
  // rotating offset taken from the deterministic settle counter, so the
  // order is a pure function of the search so far.
  const cellProbe = (grid) => {
    const total = grid.length;
    const start = (settleCalls * 977) % total;
    let tried = 0;
    let changed = false;
    for (let t = 0; t < total && tried < CELL_TRIALS; t++) {
      const cell = (start + t) % total;
      if (grid[cell] !== UNKNOWN) continue;
      tried++;
      const y = (cell / W) | 0;
      const x = cell % W;
      if (bump()) return { status: 'exhausted' };
      const a = grid.slice();
      a[cell] = FILLED;
      rowDirty[y] = 1; colDirty[x] = 1;
      const sa = propagate(S, a, rowDirty, colDirty, rowQ, colQ);
      rowDirty.fill(0); colDirty.fill(0);
      if (sa === 'solved') { adopt(grid, a); return { status: 'solved' }; }
      if (bump()) return { status: 'exhausted' };
      const b = grid.slice();
      b[cell] = EMPTY;
      rowDirty[y] = 1; colDirty[x] = 1;
      const sb = propagate(S, b, rowDirty, colDirty, rowQ, colQ);
      rowDirty.fill(0); colDirty.fill(0);
      if (sb === 'solved') { adopt(grid, b); return { status: 'solved' }; }
      if (sa === 'contradiction' && sb === 'contradiction') return { status: 'contradiction' };
      if (sa === 'contradiction') { adopt(grid, b); changed = true; }
      else if (sb === 'contradiction') { adopt(grid, a); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i];
            changed = true;
            rowDirty[(i / W) | 0] = 1;
            colDirty[i % W] = 1;
          }
        }
      }
    }
    return { status: changed ? 'progress' : 'stuck' };
  };

  // Settle a grid: propagate, probe lines, probe cells, repeat while any
  // of them makes progress. When nothing moves, hand back the best probe
  // survivors (already propagated) or the branch candidate for search.
  const settle = (grid) => {
    settleCalls++;
    for (;;) {
      if (bump()) return { status: 'exhausted' };
      const st = propagate(S, grid, rowDirty, colDirty, rowQ, colQ);
      if (st !== 'stuck') return { status: st };
      const trials = { n: 0 };
      const cands = lineCandidates(grid);
      let best = null;
      let progressed = false;
      for (const c of cands) {
        if (!c.placements) continue;
        const pr = probeLine(grid, c, trials);
        if (pr.status === 'solved') return { status: 'solved' };
        if (pr.status === 'contradiction') return { status: 'contradiction' };
        if (pr.status === 'exhausted') return { status: 'exhausted' };
        if (pr.status === 'progress') { progressed = true; break; }
        if (pr.survivors && !best) best = { cand: c, survivors: pr.survivors };
        if (pr.capped) break;
      }
      if (progressed) continue;
      const cp = cellProbe(grid);
      if (cp.status === 'solved') return { status: 'solved' };
      if (cp.status === 'contradiction') return { status: 'contradiction' };
      if (cp.status === 'exhausted') return { status: 'exhausted' };
      if (cp.status === 'progress') continue;
      if (best) return { status: 'stuck', survivors: best.survivors, branch: best.cand };
      return { status: 'stuck', survivors: null, branch: null };
    }
  };

  const dfs = (grid) => {
    if (exhausted) return null;
    nodes++;
    const r = settle(grid);
    if (r.status === 'solved') return grid;
    if (r.status !== 'stuck') return null;
    if (r.survivors) {
      for (const g of r.survivors) {
        rowDirty.fill(0);
        colDirty.fill(0);
        const res = dfs(g);
        if (res) return res;
        if (exhausted) return null;
      }
      return null;
    }
    // No probing survivors: branch by hand. Prefer the candidate settle
    // already counted when its placements are enumerable; otherwise take
    // the fewest-unknowns line and count it now.
    let branch = null;
    let count = 0;
    let placements = null;
    if (r.branch && r.branch.count >= 2 && r.branch.count <= PLACE_CAP) {
      branch = { isRow: r.branch.isRow, index: r.branch.index, first: -1 };
      count = r.branch.count;
      placements = r.branch.placements;
    } else {
      branch = pickBranchLine(S, grid);
      if (!branch) return null;
      const { isRow, index } = branch;
      const L = isRow ? W : H;
      const clue = isRow ? puzzle.rows[index] : puzzle.cols[index];
      const line = new Int8Array(L);
      if (isRow) for (let x = 0; x < W; x++) line[x] = grid[index * W + x];
      else for (let y = 0; y < H; y++) line[y] = grid[y * W + index];
      count = countPlacements(line, clue, COUNT_CAP, S.tmp);
      if (count > 1 && count <= PLACE_CAP) {
        placements = [];
        enumPlacements(line, clue, placements);
      }
    }
    const { isRow, index } = branch;
    if (placements) {
      for (const pl of placements) {
        const g = grid.slice();
        applyPlacement(g, isRow, index, pl);
        const res = dfs(g);
        if (res) return res;
        if (exhausted) return null;
        rowDirty.fill(0);
        colDirty.fill(0);
      }
      return null;
    }
    // Too many placements to enumerate: split on the line's first
    // undecided cell instead.
    const first = (() => {
      if (isRow) { for (let x = 0; x < W; x++) if (grid[index * W + x] === UNKNOWN) return x; }
      else { for (let y = 0; y < H; y++) if (grid[y * W + index] === UNKNOWN) return y; }
      return -1;
    })();
    if (first < 0) return null;
    const cell = isRow ? index * W + first : first * W + index;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      if (isRow) colDirty[cell % W] = 1; else rowDirty[(cell / W) | 0] = 1;
      const res = dfs(g);
      if (res) return res;
      if (exhausted) return null;
      rowDirty.fill(0);
      colDirty.fill(0);
    }
    return null;
  };

  rowDirty.fill(1);
  colDirty.fill(1);
  const solved = dfs(start);
  return { grid: solved ?? start, solved: solved !== null, nodes, work, exhausted };
}

// ---- driver: solve every instance in order under the shared budget ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let globalLeft = GLOBAL_WORK;
for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  let out;
  try {
    const budget = Math.min(nodeBudget(puzzle.width * puzzle.height), globalLeft);
    const { grid, work } = solvePuzzle(puzzle, budget);
    globalLeft -= work;
    if (globalLeft < 0) globalLeft = 0;
    const lines = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    out = lines.join('\n') + '\n';
  } catch {
    out = Array.from({ length: puzzle.height }, () => '.'.repeat(puzzle.width)).join('\n') + '\n';
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out);
}
