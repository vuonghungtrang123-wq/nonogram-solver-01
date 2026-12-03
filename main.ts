// Nonogram solver, written from scratch.
// Strategy: exact line deduction via a forward/backward DP over the
// (block, in-block offset) state machine, iterated to a fixed point
// through a queue of changed lines; when propagation stalls, branch
// on the line with the fewest exact placements (enumerated, capped),
// otherwise on a single cell. Search is budgeted by nodes, never by
// the clock, so repeated runs are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------- line state machine (per clue, precomputed once) ----------
interface LineInfo {
  n: number;
  clue: number[];
  states: number; // number of states
  transEmpty: Int32Array; // state -> state, -1 invalid
  transFilled: Int32Array;
  fwd: Uint8Array; // (n+1) * states
  bwd: Uint8Array;
  endStates: number[];
  active: Int32Array; // (n+1) * states, per-position list of fwd-active states
  activeCount: Int32Array; // n+1
}

function buildLineInfo(clue: number[], n: number): LineInfo {
  const k = clue.length;
  // States: gap(j) = between blocks, j blocks done, next cell free;
  // sep(j) = block j-1 just ended, next cell must be empty;
  // in(j,t) = inside block j, t cells placed so far.
  const gapId = new Int32Array(k + 1);
  const sepId = new Int32Array(k + 1);
  const inId: Int32Array[] = [];
  let s = 0;
  gapId[0] = s++;
  for (let j = 0; j < k; j++) {
    const row = new Int32Array(clue[j]);
    for (let t = 1; t < clue[j]; t++) row[t] = s++;
    inId.push(row);
    sepId[j + 1] = s++;
    gapId[j + 1] = s++;
  }
  const states = s;
  const transEmpty = new Int32Array(states).fill(-1);
  const transFilled = new Int32Array(states).fill(-1);
  for (let j = 0; j <= k; j++) {
    const g = gapId[j];
    transEmpty[g] = g;
    if (j < k) {
      transFilled[g] = clue[j] === 1 ? sepId[j + 1] : inId[j][1];
    }
    if (j > 0) {
      const sp = sepId[j];
      transEmpty[sp] = gapId[j];
    }
    if (j < k) {
      for (let t = 1; t < clue[j]; t++) {
        const id = inId[j][t];
        transFilled[id] = t + 1 < clue[j] ? inId[j][t + 1] : sepId[j + 1];
      }
    }
  }
  return {
    n, clue, states, transEmpty, transFilled,
    fwd: new Uint8Array((n + 1) * states),
    bwd: new Uint8Array((n + 1) * states),
    endStates: [gapId[k], sepId[k]],
    active: new Int32Array((n + 1) * states),
    activeCount: new Int32Array(n + 1),
  };
}

// Deduce a line's cells from its known values.
// known: Int8Array length n (-1/0/1). Returns 0 ok, -1 contradiction,
// and writes forced values into `out` (only for unknown cells; -1 = not forced).
function deduceLine(info: LineInfo, known: Int8Array, out: Int8Array): number {
  const { n, states, transEmpty, transFilled, fwd, bwd, active, activeCount } = info;
  fwd.fill(0);
  bwd.fill(0);
  activeCount.fill(0);
  const start = 0; // gap(0) is always state 0 by construction
  fwd[start] = 1;
  active[0] = start;
  activeCount[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * states;
    const next = (i + 1) * states;
    const kv = known[i];
    const na = activeCount[i];
    for (let ai = 0; ai < na; ai++) {
      const st = active[base + ai];
      if (kv !== FILLED) {
        const ns = transEmpty[st];
        if (ns >= 0 && !fwd[next + ns]) {
          fwd[next + ns] = 1;
          active[next + activeCount[i + 1]] = ns;
          activeCount[i + 1]++;
        }
      }
      if (kv !== EMPTY) {
        const ns = transFilled[st];
        if (ns >= 0 && !fwd[next + ns]) {
          fwd[next + ns] = 1;
          active[next + activeCount[i + 1]] = ns;
          activeCount[i + 1]++;
        }
      }
    }
  }
  if (!info.endStates.some((e) => fwd[n * states + e])) return -1;
  for (const e of info.endStates) bwd[n * states + e] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * states;
    const next = (i + 1) * states;
    const kv = known[i];
    const na = activeCount[i];
    for (let ai = 0; ai < na; ai++) {
      const st = active[base + ai];
      let ok = 0;
      if (kv !== FILLED) {
        const ns = transEmpty[st];
        if (ns >= 0 && bwd[next + ns]) ok = 1;
      }
      if (!ok && kv !== EMPTY) {
        const ns = transFilled[st];
        if (ns >= 0 && bwd[next + ns]) ok = 1;
      }
      bwd[base + st] = ok;
    }
  }
  for (let i = 0; i < n; i++) {
    if (known[i] !== UNKNOWN) { out[i] = known[i]; continue; }
    const base = i * states;
    const next = (i + 1) * states;
    let canEmpty = 0;
    let canFilled = 0;
    const na = activeCount[i];
    for (let ai = 0; ai < na; ai++) {
      const st = active[base + ai];
      const ne = transEmpty[st];
      if (ne >= 0 && bwd[next + ne]) canEmpty = 1;
      const nf = transFilled[st];
      if (nf >= 0 && bwd[next + nf]) canFilled = 1;
      if (canEmpty && canFilled) break;
    }
    if (!canEmpty && !canFilled) return -1;
    out[i] = canFilled && !canEmpty ? FILLED : !canFilled && canEmpty ? EMPTY : UNKNOWN;
  }
  return 0;
}

// Exact number of placements of a line consistent with its known
// cells, capped at `cap` (counting via the same state machine).
function countPlacements(info: LineInfo, known: Int8Array, cap: number): number {
  const { n, states, transEmpty, transFilled, endStates } = info;
  const cnt = new Float64Array((n + 1) * states);
  cnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * states;
    const next = (i + 1) * states;
    const kv = known[i];
    for (let st = 0; st < states; st++) {
      const c = cnt[base + st];
      if (c === 0) continue;
      if (kv !== FILLED) {
        const ns = transEmpty[st];
        if (ns >= 0) cnt[next + ns] = Math.min(cap, cnt[next + ns] + c);
      }
      if (kv !== EMPTY) {
        const ns = transFilled[st];
        if (ns >= 0) cnt[next + ns] = Math.min(cap, cnt[next + ns] + c);
      }
    }
  }
  let total = 0;
  for (const e of endStates) total = Math.min(cap, total + cnt[n * states + e]);
  return total;
}

// ---------- puzzle ----------
interface Puzzle {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
  rowInfo: LineInfo[];
  colInfo: LineInfo[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rowClues = lines.slice(1, 1 + h).map(clue);
  const colClues = lines.slice(1 + h, 1 + h + w).map(clue);
  return {
    w, h, rowClues, colClues,
    rowInfo: rowClues.map((c) => buildLineInfo(c, w)),
    colInfo: colClues.map((c) => buildLineInfo(c, h)),
  };
}

const PropStatus = { Solved: 0, Stuck: 1, Contradiction: 2 } as const;

// Propagate on grid (Int8Array, -1 unknown). queue holds line ids:
// 0..h-1 rows, h..h+w-1 cols. Mutates grid. Returns status.
function propagate(p: Puzzle, grid: Int8Array, queue: number[]): PropStatus {
  const { w, h } = p;
  const inQueue = new Uint8Array(h + w);
  for (const q of queue) inQueue[q] = 1;
  const known = new Int8Array(70);
  const out = new Int8Array(70);
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    let info: LineInfo;
    let n: number;
    let isRow: boolean;
    if (id < h) { info = p.rowInfo[id]; n = w; isRow = true; }
    else { info = p.colInfo[id - h]; n = h; isRow = false; }
    let hasUnknown = false;
    for (let i = 0; i < n; i++) {
      known[i] = isRow ? grid[id * w + i] : grid[i * w + (id - h)];
      if (known[i] === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) {
      // Direct verification: scan the blocks and compare with the clue.
      const clue = isRow ? p.rowClues[id] : p.colClues[id - h];
      let bi = 0;
      let run = 0;
      for (let i = 0; i <= n; i++) {
        const v = i < n ? known[i] : EMPTY;
        if (v === FILLED) { run++; continue; }
        if (run > 0) {
          if (bi >= clue.length || clue[bi] !== run) return PropStatus.Contradiction;
          bi++;
          run = 0;
        }
      }
      if (bi !== clue.length) return PropStatus.Contradiction;
      continue;
    }
    if (deduceLine(info, known, out) < 0) return PropStatus.Contradiction;
    for (let i = 0; i < n; i++) {
      if (known[i] !== UNKNOWN || out[i] === UNKNOWN) continue;
      const x = isRow ? i : id - h;
      const y = isRow ? id : i;
      grid[y * w + x] = out[i];
      const perp = isRow ? h + x : y;
      if (!inQueue[perp]) { inQueue[perp] = 1; queue.push(perp); }
    }
  }
  for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) return PropStatus.Stuck;
  return PropStatus.Solved;
}

function allLines(p: Puzzle): number[] {
  const q: number[] = [];
  for (let i = 0; i < p.h + p.w; i++) q.push(i);
  return q;
}

// Enumerate placements of a line consistent with known cells, guided
// by the DP tables (only transitions the backward pass proves can
// complete are followed, so no exponential dead-end exploration).
// `info` must be the line's LineInfo; deduceLine is run first to fill
// its fwd/bwd tables. Placements are Uint8Array(n) of 0/1, capped.
function enumeratePlacements(
  info: LineInfo, known: Int8Array, cap: number,
): Int8Array[] {
  const { n, transEmpty, transFilled, fwd, bwd, endStates } = info;
  const out0 = new Int8Array(n);
  if (deduceLine(info, known, out0) < 0) return [];
  const res: Int8Array[] = [];
  const cur = new Int8Array(n);
  function rec(i: number, st: number): void {
    if (res.length >= cap) return;
    if (i === n) {
      if (endStates.indexOf(st) >= 0) res.push(cur.slice());
      return;
    }
    const next = (i + 1) * info.states;
    const ne = transEmpty[st];
    if (ne >= 0 && known[i] !== FILLED && bwd[next + ne]) {
      cur[i] = EMPTY;
      rec(i + 1, ne);
      if (res.length >= cap) return;
    }
    const nf = transFilled[st];
    if (nf >= 0 && known[i] !== EMPTY && bwd[next + nf]) {
      cur[i] = FILLED;
      rec(i + 1, nf);
    }
  }
  rec(0, 0);
  return res;
}

interface SearchState {
  nodes: number;
  nodeLimit: number;
  exhausted: boolean;
}

// Probing: for each unknown cell, try both values with propagation.
// A value that contradicts forces the other value. Returns the solved
// grid, or null when probing neither solved nor contradicted the puzzle
// (grid is then mutated with every forced cell found, within budget).
// `budget` counts trial propagations; 0 means no probing.
function probe(p: Puzzle, grid: Int8Array, budget: number): Int8Array | null {
  const { w, h } = p;
  let probes = 0;
  for (;;) {
    let forced = false;
    let done = true;
    for (let idx = 0; idx < w * h; idx++) {
      if (grid[idx] === UNKNOWN) {
        done = false;
        const y = Math.floor(idx / w);
        const x = idx % w;
        for (const v of [FILLED, EMPTY] as const) {
          if (probes >= budget) return null;
          probes++;
          const copy = grid.slice();
          copy[idx] = v;
          const s = propagate(p, copy, [y, h + x]);
          if (s === PropStatus.Solved) return copy;
          if (s === PropStatus.Contradiction) {
            grid[idx] = v === FILLED ? EMPTY : FILLED;
            const s2 = propagate(p, grid, [y, h + x]);
            if (s2 === PropStatus.Solved) return grid;
            if (s2 === PropStatus.Contradiction) return null;
            forced = true;
            break;
          }
        }
      }
    }
    if (done) return grid;
    if (!forced) return null;
  }
}

function search(p: Puzzle, grid: Int8Array, st: SearchState, queue: number[], depth: number): Int8Array | null {
  st.nodes++;
  if (st.nodes > st.nodeLimit) { st.exhausted = true; return null; }
  const { w, h } = p;
  const status = propagate(p, grid, queue);
  if (status === PropStatus.Solved) return grid;
  if (status === PropStatus.Contradiction) return null;
  if (st.exhausted) return null;
  if (depth <= 1) {
    const maxSide = Math.max(w, h);
    const probed = probe(p, grid, depth === 0 ? (maxSide > 50 ? 6000 : 60000) : (maxSide > 50 ? 1000 : 5000));
    if (probed !== null) {
      // probing solved it, or forced cells and re-propagated to solved
      let allKnown = true;
      for (let i = 0; i < w * h; i++) if (probed[i] === UNKNOWN) { allKnown = false; break; }
      if (allKnown) return probed;
    }
    const s2 = propagate(p, grid, allLines(p));
    if (s2 === PropStatus.Solved) return grid;
    if (s2 === PropStatus.Contradiction) return null;
  }

  // Candidate lines: fewest unknown cells first. Count placements
  // (cheap DP) for the first few candidates and branch on the line
  // with the fewest placements; enumerate placements only for it.
  const unknownCount = new Int32Array(h + w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) { unknownCount[y]++; unknownCount[h + x]++; }
    }
  }
  const cand: number[] = [];
  for (let id = 0; id < h + w; id++) if (unknownCount[id] > 0) cand.push(id);
  cand.sort((a, b) => unknownCount[a] - unknownCount[b]);
  const known = new Int8Array(70);
  let bestLine = -1;
  let bestCount = 65;
  for (let ci = 0; ci < Math.min(12, cand.length); ci++) {
    const id = cand[ci];
    const isRow = id < h;
    const n = isRow ? w : h;
    for (let i = 0; i < n; i++) {
      known[i] = isRow ? grid[id * w + i] : grid[i * w + (id - h)];
    }
    const info = isRow ? p.rowInfo[id] : p.colInfo[id - h];
    const c = countPlacements(info, known.subarray(0, n), 65);
    if (c > 1 && c < bestCount) {
      bestCount = c;
      bestLine = id;
      if (bestCount <= 2) break;
    }
  }
  // Branch on placements only when the line is tightly constrained
  // (few placements); otherwise a 64-way branch is useless and a
  // single-cell branch (factor 2) is better.
  let bestPlacements: Int8Array[] | null = null;
  if (bestLine >= 0 && bestCount <= 8) {
    const isRow = bestLine < h;
    const n = isRow ? w : h;
    for (let i = 0; i < n; i++) {
      known[i] = isRow ? grid[bestLine * w + i] : grid[i * w + (bestLine - h)];
    }
    const info = isRow ? p.rowInfo[bestLine] : p.colInfo[bestLine - h];
    bestPlacements = enumeratePlacements(info, known.subarray(0, n), 65);
  }
  if (bestPlacements !== null && bestLine >= 0) {
    const isRow = bestLine < h;
    const n = isRow ? w : h;
    for (const pl of bestPlacements) {
      const copy = grid.slice();
      const q: number[] = [bestLine];
      for (let i = 0; i < n; i++) {
        if (isRow) { copy[bestLine * w + i] = pl[i]; q.push(h + i); }
        else { copy[i * w + (bestLine - h)] = pl[i]; q.push(i); }
      }
      const r = search(p, copy, st, q, depth + 1);
      if (r !== null) return r;
      if (st.exhausted) return null;
    }
    return null;
  }
  // Single-cell branch: first unknown cell of the most constrained
  // line; try the value most placements of that line agree on first.
  const lineId = bestLine >= 0 ? bestLine : cand[0];
  const isRow = lineId < h;
  let cell = -1;
  let cellPos = -1;
  if (isRow) {
    for (let x = 0; x < w; x++) if (grid[lineId * w + x] === UNKNOWN) { cell = lineId * w + x; cellPos = x; break; }
  } else {
    for (let y = 0; y < h; y++) if (grid[y * w + (lineId - h)] === UNKNOWN) { cell = y * w + (lineId - h); cellPos = y; break; }
  }
  if (cell < 0) return null;
  const cy = Math.floor(cell / w);
  const cx = cell % w;
  let order: number[] = [FILLED, EMPTY];
  if (bestPlacements !== null) {
    let filled = 0;
    for (const pl of bestPlacements) if (pl[cellPos] === FILLED) filled++;
    order = filled * 2 >= bestPlacements.length ? [FILLED, EMPTY] : [EMPTY, FILLED];
  }
  for (const v of order) {
    const copy = grid.slice();
    copy[cell] = v;
    const r = search(p, copy, st, [cy, h + cx], depth + 1);
    if (r !== null) return r;
    if (st.exhausted) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle, nodeLimit: number): Int8Array {
  const grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
  const st: SearchState = { nodes: 0, nodeLimit, exhausted: false };
  const solved = search(p, grid, st, allLines(p), 0);
  if (solved !== null) return solved;
  // Unsolved / budget exhausted: return the propagated partial grid with
  // unknowns as empty (always a validly formatted answer).
  const partial = new Int8Array(p.w * p.h).fill(UNKNOWN);
  propagate(p, partial, allLines(p));
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return partial;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Node budget shared across the set, allocated per puzzle by size.
  // Large puzzles get more; the total is bounded regardless of stalls.
  const budgets: number[] = [];
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const [w, h] = text.trim().split('\n')[0].split(' ').map(Number);
    const size = Math.max(w, h);
    const b = size <= 30 ? 12000 : size <= 50 ? 15000 : 1200;
    budgets.push(b);
  }
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx];
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const solved = solvePuzzle(p, budgets[idx]);
    const rows: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let row = '';
      for (let x = 0; x < p.w; x++) row += solved[y * p.w + x] === FILLED ? '#' : '.';
      rows.push(row);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
