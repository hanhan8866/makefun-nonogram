// Nonogram solver v2 (experiment): fast allocation-free DP line solver,
// placement-count line branching, optional line probing at the root.
// Env knobs: V2_BIG (work budget for >50 puzzles), V2_SMALL (<=50),
// V2_CAP (max placements to branch on), V2_PROBE (0/1: line probing at root),
// V2_PROBE_MAX (max placements per line to probe).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
let WORK = 0;
let WORK_LIMIT = 60000;
const BIG = 100000;
const SMALL = 300000;
const CAP = Number(process.env.V2_CAP ?? 64);
const PROBE = process.env.V2_PROBE === '1';
const PROBE_MAX = Number(process.env.V2_PROBE_MAX ?? 16);
const BRANCH = 'cell';
const CPROBE = process.env.V2_CPROBE === '1'; // cell probing at depth 0 only

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

const MAXL = 70, MAXK = 40;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const emptyBefore = new Int32Array(MAXL + 1);
const filledBefore = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);
const cntF = new Int32Array((MAXK + 1) * (MAXL + 1));

// Solve one line exactly. Writes every cell all consistent placements agree on into `out`.
// Returns false on contradiction.
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length, k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;
  const S = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * S] = 0; // j blocks in 0 cells: impossible (scratch reuse!)
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S, prev = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * S + L] !== 1) return false;
  const S2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * S2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * S2 + L] = 0; // blocks left but no cells: impossible (scratch reuse!)
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S2, next = (j + 1) * S2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * S2 + e] === 1 : e < L && line[e] !== F && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] === 1 && bwd[j * S2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * S + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * S2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * S2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Count consistent placements of a line, capped at cap+1 (so >cap means "too many").
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length, k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;
  const S = L + 1;
  const LIM = cap + 1;
  for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) cntF[j * S] = 0; // j blocks in 0 cells: impossible (scratch reuse!)
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S, prev = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let v = cntF[base + i - 1] > 0 && line[i - 1] !== F ? cntF[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const add = j === 1 ? cntF[s] : s >= 1 && line[s - 1] !== F ? cntF[prev + s - 1] : 0;
        v += add;
        if (v > LIM) v = LIM;
      }
      cntF[base + i] = v;
    }
  }
  return cntF[k * S + L];
}

// Enumerate consistent placements of a line (as Int8Array of F/E), up to cap.
function enumPlacements(line: Int8Array, clue: number[], cap: number, out: Int8Array[]): number {
  const L = line.length, k = clue.length;
  const cur = new Int8Array(L).fill(E);
  let count = 0;
  const rec = (j: number, pos: number): void => {
    if (count >= cap) return;
    if (j === k) {
      // Cells after the last block (including its mandatory separator) must hold no known fill.
      const from = k > 0 ? pos - 1 : pos;
      for (let i = from; i < L; i++) if (line[i] === F) return;
      out.push(cur.slice());
      count++;
      return;
    }
    const len = clue[j];
    // minimum space needed for remaining blocks after this one
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
    for (let s = pos; s + len + rest <= L; s++) {
      let ok = true;
      for (let i = s; i < s + len; i++) if (line[i] === E) { ok = false; break; }
      if (!ok) continue;
      // Cells between the previous block (incl. its separator) and this start must hold no known fill.
      const gapStart = j > 0 ? pos - 1 : pos;
      for (let i = gapStart; i < s; i++) if (line[i] === F) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) cur[i] = F;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = E;
      if (count >= cap) return;
      if (line[s] === F) break; // a filled cell must be covered by this block; later starts miss it
    }
  };
  rec(0, 0);
  return count;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const clueOf = (cells: number[]) => {
    const out: number[] = []; let run = 0;
    for (const c of cells) { if (c === F) run++; else if (run) { out.push(run); run = 0; } }
    if (run) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++) {
    const row: number[] = [];
    for (let x = 0; x < p.w; x++) row.push(grid[y * p.w + x]);
    if (!same(clueOf(row), p.rows[y])) return false;
  }
  for (let x = 0; x < p.w; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.h; y++) col.push(grid[y * p.w + x]);
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

function propagate(p: Puzzle, grid: Int8Array, dr0?: Uint8Array, dc0?: Uint8Array): 'solved' | 'stuck' | 'contradiction' {
  const { w: W, h: H } = p;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  const rowDirty = dr0 ?? new Uint8Array(H).fill(1), colDirty = dc0 ?? new Uint8Array(W).fill(1);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (!unk) continue;
      if (++WORK > WORK_LIMIT) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
      if (!unk) continue;
      if (++WORK > WORK_LIMIT) return 'stuck';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// Pick the line with fewest placements in [2, CAP] using EXACT counts
// (capped counting would truncate the branch and lose the true placement).
function pickBranch(p: Puzzle, grid: Int8Array): { isRow: boolean; idx: number; placements: Int8Array[] } | null {
  const { w: W, h: H } = p;
  let best: { isRow: boolean; idx: number; placements: Int8Array[] } | null = null;
  let bestN = Infinity;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) { buf[x] = grid[y * W + x]; if (buf[x] === U) unk++; }
    if (!unk) continue;
    const n = countPlacements(buf.subarray(0, W), p.rows[y], 1000000);
    if (n >= 2 && n <= CAP && n < bestN) {
      const pls: Int8Array[] = [];
      enumPlacements(buf.subarray(0, W), p.rows[y], CAP, pls);
      if (pls.length >= 2 && pls.length === n) { best = { isRow: true, idx: y, placements: pls }; bestN = pls.length; if (bestN === 2) return best; }
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) { buf[y] = grid[y * W + x]; if (buf[y] === U) unk++; }
    if (!unk) continue;
    const n = countPlacements(buf.subarray(0, H), p.cols[x], 1000000);
    if (n >= 2 && n <= CAP && n < bestN) {
      const pls: Int8Array[] = [];
      enumPlacements(buf.subarray(0, H), p.cols[x], CAP, pls);
      if (pls.length >= 2 && pls.length === n) { best = { isRow: false, idx: x, placements: pls }; bestN = pls.length; if (bestN === 2) return best; }
    }
  }
  return best;
}

// Cell branching (old solver's rule): first unknown cell of the line with fewest unknowns.
function branchCell(p: Puzzle, grid: Int8Array): number {
  let best = -1, bestN = Infinity;
  for (let y = 0; y < p.h; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < p.w; x++) if (grid[y * p.w + x] === U) { n++; if (first < 0) first = y * p.w + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < p.w; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < p.h; y++) if (grid[y * p.w + x] === U) { n++; if (first < 0) first = y * p.w + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// Line probing at the root: for lines with <= PROBE_MAX placements, try each
// placement + propagate; intersect what all surviving placements agree on.
function lineProbe(p: Puzzle, grid: Int8Array): 'solved' | 'stuck' | 'contradiction' {
  const { w: W, h: H } = p;
  for (let round = 0; round < 8; round++) {
    let changed = false;
    const st0 = propagate(p, grid);
    if (st0 !== 'stuck') return st0;
    // gather candidate lines
    const cands: { isRow: boolean; idx: number }[] = [];
    const buf = new Int8Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { buf[x] = grid[y * W + x]; if (buf[x] === U) unk++; }
      if (!unk) continue;
      if (countPlacements(buf.subarray(0, W), p.rows[y], PROBE_MAX) <= PROBE_MAX) cands.push({ isRow: true, idx: y });
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { buf[y] = grid[y * W + x]; if (buf[y] === U) unk++; }
      if (!unk) continue;
      if (countPlacements(buf.subarray(0, H), p.cols[x], PROBE_MAX) <= PROBE_MAX) cands.push({ isRow: false, idx: x });
    }
    for (const c of cands) {
      if (WORK > WORK_LIMIT) return 'stuck';
      const L = c.isRow ? W : H;
      const line = new Int8Array(L);
      for (let i = 0; i < L; i++) line[i] = c.isRow ? grid[c.idx * W + i] : grid[i * W + c.idx];
      const pls: Int8Array[] = [];
      enumPlacements(line, c.isRow ? p.rows[c.idx] : p.cols[c.idx], PROBE_MAX, pls);
      if (pls.length < 2) continue;
      const agree = new Int8Array(L).fill(-1);
      let survivors = 0;
      for (const pl of pls) {
        const g = grid.slice();
        for (let i = 0; i < L; i++) g[(c.isRow ? c.idx * W + i : i * W + c.idx)] = pl[i];
        const st = propagate(p, g);
        if (st === 'contradiction') continue;
        if (st === 'solved') { grid.set(g); return 'solved'; }
        survivors++;
        for (let i = 0; i < grid.length; i++) {
          if (g[i] === U) { agree[i] = -2; continue; }
          if (agree[i] === -1) agree[i] = g[i];
          else if (agree[i] >= 0 && agree[i] !== g[i]) agree[i] = -2;
        }
        if (WORK > WORK_LIMIT) return 'stuck';
      }
      if (survivors === 0) return 'contradiction';
      for (let i = 0; i < grid.length; i++) {
        if (agree[i] >= 0 && grid[i] === U) { grid[i] = agree[i]; changed = true; }
      }
    }
    if (!changed) return 'stuck';
  }
  return 'stuck';
}

const DEBUG = process.env.V2_DEBUG === '1';
let NODES = 0, MAXDEPTH = 0;

// Cell probing (kit's probe): try each unknown cell both ways with line solving;
// a value that contradicts is ruled out, cells both trials agree on are set.
function cellProbe(p: Puzzle, grid: Int8Array): 'solved' | 'stuck' | 'contradiction' {
  let r = propagate(p, grid);
  if (r !== 'stuck') return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const results: ('solved' | 'stuck' | 'contradiction')[] = [];
      const trials: Int8Array[] = [];
      for (const v of [F, E] as const) {
        const g = grid.slice(); g[cell] = v;
        const dr = new Uint8Array(p.h); dr[(cell / p.w) | 0] = 1;
        const dc = new Uint8Array(p.w); dc[cell % p.w] = 1;
        const st = propagate(p, g, dr, dc);
        trials.push(g); results.push(st);
        if (st === 'solved') { grid.set(g); return 'solved'; }
      }
      if (results[0] === 'contradiction' && results[1] === 'contradiction') return 'contradiction';
      if (results[0] === 'contradiction') { grid.set(trials[1]); moved = true; continue; }
      if (results[1] === 'contradiction') { grid.set(trials[0]); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && trials[0][i] !== U && trials[0][i] === trials[1][i]) { grid[i] = trials[0][i]; changed = true; }
      }
      if (changed) {
        moved = true;
        const st = propagate(p, grid);
        if (st !== 'stuck') return st;
      }
      if (WORK > WORK_LIMIT) return 'stuck';
    }
  }
  return 'stuck';
}

function search(p: Puzzle, grid: Int8Array, depth: number, dr0?: Uint8Array, dc0?: Uint8Array): boolean {
  NODES++;
  if (depth > MAXDEPTH) MAXDEPTH = depth;
  const st = PROBE && depth === 0 ? lineProbe(p, grid) : CPROBE && depth === 0 ? cellProbe(p, grid) : propagate(p, grid, dr0, dc0);
  if (st === 'solved') return true;
  if (st === 'contradiction' || WORK > WORK_LIMIT) return false;
  if (BRANCH === 'cell') {
    const cell = branchCell(p, grid);
    if (cell < 0) return false;
    for (const v of [F, E] as const) {
      const g = grid.slice(); g[cell] = v;
      const dr = new Uint8Array(p.h); dr[(cell / p.w) | 0] = 1;
      const dc = new Uint8Array(p.w); dc[cell % p.w] = 1;
      if (search(p, g, depth + 1, dr, dc)) { grid.set(g); return true; }
      if (WORK > WORK_LIMIT) return false;
    }
    return false;
  }
  const br = pickBranch(p, grid);
  if (!br) {
    // No line has few enough placements: fall back to cell branching (complete).
    const cell = branchCell(p, grid);
    if (cell < 0) return false;
    for (const v of [F, E] as const) {
      const g = grid.slice(); g[cell] = v;
      const dr = new Uint8Array(p.h); dr[(cell / p.w) | 0] = 1;
      const dc = new Uint8Array(p.w); dc[cell % p.w] = 1;
      if (search(p, g, depth + 1, dr, dc)) { grid.set(g); return true; }
      if (WORK > WORK_LIMIT) return false;
    }
    return false;
  }
  const { w: W } = p;
  for (const pl of br.placements) {
    const g = grid.slice();
    for (let i = 0; i < pl.length; i++) g[(br.isRow ? br.idx * W + i : i * W + br.idx)] = pl[i];
    const dr = new Uint8Array(p.h); if (br.isRow) dr[br.idx] = 1; else dr.fill(1);
    const dc = new Uint8Array(p.w); if (!br.isRow) dc[br.idx] = 1; else dc.fill(1);
    if (search(p, g, depth + 1, dr, dc)) { grid.set(g); return true; }
    if (WORK > WORK_LIMIT) return false;
  }
  return false;
}

function solveOne(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.w * p.h);
  const saved = WORK_LIMIT;
  WORK_LIMIT = WORK + ((p.w <= 50 && p.h <= 50) ? SMALL : BIG);
  search(p, grid, 0);
  WORK_LIMIT = saved;
  return grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const before = WORK;
  const grid = solveOne(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.h; y++) {
    let row = '';
    for (let x = 0; x < puzzle.w; x++) row += grid[y * puzzle.w + x] === F ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  if (process.env.V2_LOG) console.error(`${id}: work=${WORK - before} nodes=${NODES} maxdepth=${MAXDEPTH}`);
  NODES = 0; MAXDEPTH = 0;
}
