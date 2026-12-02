import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FILLED = 1, EMPTY = 2;
const CONFLICT = -1, STABLE = 0, SOLVED = 1, LIMIT = 2;
const CACHE_SIZE = 1 << 16;
const CACHE_STRIDE = 14;

type Line = {
  cells: Int32Array;
  runs: number[];
  starts: Int32Array;
  slack: number;
  length: number;
  fillTotal: number;
  words: Int32Array;
  unknown: number;
  filled: number;
  conflicts: number;
};

function lowBits(count: number): number {
  return count >= 32 ? -1 : (1 << count) - 1;
}

function readWord(words: Int32Array, base: number, start: number): number {
  const i = base + (start >>> 5);
  const shift = start & 31;
  return (words[i] >>> shift) | (shift === 0 ? 0 : words[i + 1] << (32 - shift));
}

function addWord(words: Int32Array, base: number, start: number, bits: number): void {
  const i = base + (start >>> 5);
  const shift = start & 31;
  words[i] |= bits << shift;
  if (shift && (bits >>> (32 - shift))) words[i + 1] |= bits >>> (32 - shift);
}

function extendRight(value: number, gate: number): number {
  value |= (value & gate) << 1;
  gate &= gate >>> 1;
  value |= (value & gate) << 2;
  gate &= gate >>> 2;
  value |= (value & gate) << 4;
  gate &= gate >>> 4;
  value |= (value & gate) << 8;
  gate &= gate >>> 8;
  return value | ((value & gate) << 16);
}

function extendLeft(value: number, gate: number): number {
  value |= (value >>> 1) & gate;
  gate &= gate >>> 1;
  value |= (value >>> 2) & gate;
  gate &= gate >>> 2;
  value |= (value >>> 4) & gate;
  gate &= gate >>> 4;
  value |= (value >>> 8) & gate;
  gate &= gate >>> 8;
  return value | ((value >>> 16) & gate);
}

class LineSolver {
  // Four words per mask, including a zero padding word for unaligned reads.
  allow = new Int32Array(8);
  dilated = new Int32Array(28);
  back = new Int32Array(96);
  blank = new Int32Array(96);
  block = new Int32Array(96);
  slowBack = new Uint8Array(97 * 97);
  slowFront = new Uint8Array(97);
  fillDelta = new Int32Array(97);
  emptyPrefix = new Uint8Array(97);

  solve(line: Line): boolean {
    this.allow.fill(0);
    if (line.slack < 0) return false;
    if (line.slack >= 32) return this.wide(line);
    const { starts, runs, words, slack } = line;
    const k = runs.length;
    const mask = lowBits(slack + 1);
    const skipMask = lowBits(slack);
    const { dilated, back, blank, block, allow } = this;

    // A layer records where the next run can start, in units of extra blanks.
    // A run step consumes its cells and (except for the last run) its separator.
    blank[k] = ~readWord(words, 0, starts[k]) & skipMask;
    back[k] = extendLeft(1 << slack, blank[k]);
    dilated[0] = words[4];
    dilated[1] = words[5];
    dilated[2] = words[6];
    let levels = 0;
    for (let j = k - 1; j >= 0; j--) {
      const start = starts[j], len = runs[j];
      const power = 31 - Math.clz32(len);
      while (levels < power) {
        const prev = 4 * levels;
        const shift = 1 << levels;
        levels++;
        for (let i = 0; i < 3; i++)
          dilated[prev + 4 + i] = dilated[prev + i] | readWord(dilated, prev, 32 * i + shift);
      }
      const group = 4 * power;
      const forbidden = readWord(dilated, group, start) |
        readWord(dilated, group, start + len - (1 << power));
      const separator = j + 1 < k ? readWord(words, 0, start + len) : 0;
      blank[j] = ~readWord(words, 0, start) & skipMask;
      block[j] = back[j + 1] & ~(forbidden | separator) & mask;
      back[j] = extendLeft(block[j], blank[j]);
      if (!back[j]) return false;
    }
    if (!(back[0] & 1)) return false;

    let front = 1;
    for (let j = 0; j <= k; j++) {
      front = extendRight(front, blank[j]);
      const start = starts[j];
      addWord(allow, 4, start, front & blank[j] & (back[j] >>> 1));
      if (j === k) break;
      const valid = front & block[j];
      const len = runs[j];
      if (j + 1 < k) addWord(allow, 4, start + len, valid);
      if (len <= 32) {
        let low = valid, high = 0, span = 1;
        while (span < len) {
          const shift = Math.min(span, len - span);
          high |= (high << shift) | (low >>> (32 - shift));
          low |= low << shift;
          span += shift;
        }
        addWord(allow, 0, start, low);
        if (high) addWord(allow, 0, start + 32, high);
      } else if (valid) {
        // The maximum difference between two starts is 31, so their runs overlap.
        const first = 31 - Math.clz32(valid & -valid);
        const end = (31 - Math.clz32(valid)) + len;
        for (let j = first; j < end; j += 32)
          addWord(allow, 0, start + j, lowBits(end - j));
      }
      front = valid;
    }
    return true;
  }

  wide(line: Line): boolean {
    const { words, starts, runs, slack, length } = line;
    const { slowBack, slowFront, fillDelta, emptyPrefix, allow } = this;
    const k = runs.length, stride = slack + 1;
    const filled = (i: number) => (words[i >>> 5] >>> (i & 31)) & 1;
    for (let i = 0; i < length; i++)
      emptyPrefix[i + 1] = emptyPrefix[i] + ((words[4 + (i >>> 5)] >>> (i & 31)) & 1);
    for (let j = k; j >= 0; j--) {
      const len = runs[j], base = j * stride;
      for (let s = slack; s >= 0; s--) {
        const i = starts[j] + s, end = i + len;
        const place = j < k && slowBack[base + stride + s] &&
          emptyPrefix[end] === emptyPrefix[i] && (j + 1 === k || !filled(end));
        slowBack[base + s] = place || (j === k && s === slack) ||
          (s < slack && !filled(i) && slowBack[base + s + 1]) ? 1 : 0;
      }
    }
    if (!slowBack[0]) return false;
    slowFront.fill(0, 0, stride);
    slowFront[0] = 1;
    fillDelta.fill(0, 0, length + 1);
    for (let j = 0; j <= k; j++) {
      const len = runs[j], base = j * stride;
      for (let s = 0; s <= slack; s++) {
        if (!slowFront[s]) continue;
        const i = starts[j] + s, end = i + len;
        slowFront[s] = 0;
        if (s < slack && !filled(i) && slowBack[base + s + 1]) {
          slowFront[s + 1] = 1;
          addWord(allow, 4, i, 1);
        }
        if (j < k && slowBack[base + stride + s] && emptyPrefix[end] === emptyPrefix[i] &&
            (j + 1 === k || !filled(end))) {
          fillDelta[i]++;
          fillDelta[end]--;
          if (j + 1 < k) addWord(allow, 4, end, 1);
          slowFront[s] = 1;
        }
      }
    }
    let covered = 0;
    for (let i = 0; i < length; i++) {
      covered += fillDelta[i];
      if (covered > 0) addWord(allow, 0, i, 1);
    }
    return true;
  }
}

function makeLine(cells: Int32Array, runs: number[]): Line {
  const starts = new Int32Array(runs.length + 1);
  let fillTotal = 0;
  for (let j = 0; j < runs.length; j++) {
    fillTotal += runs[j];
    starts[j + 1] = starts[j] + runs[j] + Number(j + 1 < runs.length);
  }
  return { cells, runs, starts, slack: cells.length - starts[runs.length], length: cells.length,
    fillTotal, words: new Int32Array(8), unknown: cells.length, filled: 0, conflicts: 0 };
}

type Choice = { cell: number; value: number };
type Frame = Choice & { mark: number; triedOther: boolean };

class Search {
  width: number;
  height: number;
  grid: Uint8Array;
  lines: Line[];
  solver = new LineSolver();
  row: Int32Array;
  col: Int32Array;
  trail: Int32Array;
  size = 0;
  queue: Int32Array;
  queued: Uint8Array;
  head = 0;
  tail = 0;
  cache = new Int32Array(CACHE_SIZE * CACHE_STRIDE);
  work = 0;
  nodes = 0;
  limit = 0;
  trial: Int32Array;
  trialValues: Uint8Array;
  candidates: number[];
  scores: Float64Array;
  learning: Learning | undefined;
  conflict = -1;

  constructor(width: number, height: number, rows: number[][], cols: number[][]) {
    this.width = width;
    this.height = height;
    const cells = width * height;
    this.grid = new Uint8Array(cells);
    this.row = new Int32Array(cells);
    this.col = new Int32Array(cells);
    this.trail = new Int32Array(cells);
    this.trial = new Int32Array(cells);
    this.trialValues = new Uint8Array(cells);
    this.candidates = Array.from({ length: cells }, (_, i) => i);
    this.scores = new Float64Array(cells);
    this.lines = [];
    for (let y = 0; y < height; y++)
      this.lines.push(makeLine(Int32Array.from({ length: width }, (_, x) => y * width + x), rows[y]));
    for (let x = 0; x < width; x++)
      this.lines.push(makeLine(Int32Array.from({ length: height }, (_, y) => y * width + x), cols[x]));
    for (let i = 0; i < cells; i++) {
      this.row[i] = (i / width) | 0;
      this.col[i] = i % width;
    }
    this.queue = new Int32Array(this.lines.length + 1);
    this.queued = new Uint8Array(this.lines.length);
  }

  enqueue(id: number): void {
    if (this.queued[id]) return;
    this.queued[id] = 1;
    this.queue[this.tail++] = id;
    if (this.tail === this.queue.length) this.tail = 0;
  }

  update(id: number, pos: number, value: number, delta: number): void {
    const line = this.lines[id];
    line.words[(value === FILLED ? 0 : 4) + (pos >>> 5)] ^= 1 << (pos & 31);
    line.unknown -= delta;
    if (value === FILLED) line.filled += delta;
  }

  assign(cell: number, value: number, source = -1): void {
    const y = this.row[cell], x = this.col[cell], colId = this.height + x;
    this.learning?.record(cell, value, source, this.size);
    this.grid[cell] = value;
    this.trail[this.size++] = cell;
    this.update(y, x, value, 1);
    this.update(colId, y, value, 1);
    if (source !== y) this.enqueue(y);
    if (source !== colId) this.enqueue(colId);
  }

  undo(mark: number): void {
    while (this.head !== this.tail) {
      this.queued[this.queue[this.head++]] = 0;
      if (this.head === this.queue.length) this.head = 0;
    }
    this.head = this.tail = 0;
    if (this.learning && this.learning.cursor > mark) this.learning.cursor = mark;
    while (this.size > mark) {
      const i = this.trail[--this.size], value = this.grid[i];
      this.update(this.row[i], this.col[i], value, -1);
      this.update(this.height + this.col[i], this.row[i], value, -1);
      this.grid[i] = 0;
    }
  }

  propagate(probeEnd = Infinity): number {
    const { cache, solver } = this;
    for (;;) {
      if (this.learning && this.learning.cursor < this.size) {
        if (!this.learning.propagate()) return CONFLICT;
      }
      if (this.head === this.tail) break;
      if (this.work >= this.limit) return LIMIT;
      if (this.work >= probeEnd) return STABLE;
      const id = this.queue[this.head++];
      if (this.head === this.queue.length) this.head = 0;
      this.queued[id] = 0;
      const line = this.lines[id], key = line.words;
      const hash = Math.imul(id + 1, 0x9e3779b1) ^ Math.imul(key[0], 0x23e89445) ^
        Math.imul(key[1], 0x2a43bbc5) ^ Math.imul(key[2], 0x6d47cd35) ^
        Math.imul(key[4], 0x381fc857) ^ Math.imul(key[5], 0x4ba7b653) ^
        Math.imul(key[6], 0x57a20f13);
      const index = ((hash ^ (hash >>> 16)) & (CACHE_SIZE - 1)) * CACHE_STRIDE;
      this.work += 16;
      const cached = cache[index] === id + 1 && cache[index + 1] === key[0] &&
          cache[index + 2] === key[1] && cache[index + 3] === key[2] &&
          cache[index + 4] === key[4] && cache[index + 5] === key[5] && cache[index + 6] === key[6];
      if (!cached) {
        this.work += 2 * (line.runs.length + 1) * (line.slack >= 32 ? line.slack + 1 : 4);
        const ok = line.filled <= line.fillTotal && line.filled + line.unknown >= line.fillTotal &&
          solver.solve(line);
        cache[index] = id + 1;
        cache[index + 1] = key[0];
        cache[index + 2] = key[1];
        cache[index + 3] = key[2];
        cache[index + 4] = key[4];
        cache[index + 5] = key[5];
        cache[index + 6] = key[6];
        cache[index + 7] = ok ? 1 : 0;
        if (ok) {
          for (let i = 0; i < 3; i++) {
            const unknown = ~(key[i] | key[i + 4]);
            cache[index + 8 + i] = solver.allow[i] & ~solver.allow[i + 4] & unknown;
            cache[index + 11 + i] = solver.allow[i + 4] & ~solver.allow[i] & unknown;
          }
        }
      }
      if (!cache[index + 7]) {
        this.conflict = id;
        line.conflicts = Math.min(200, line.conflicts + 1);
        return CONFLICT;
      }
      if (this.learning) this.learning.reasonEnd = this.size;
      for (let kind = 0; kind < 2; kind++) {
        for (let i = 0; i < 3; i++) {
          let bits = cache[index + 8 + 3 * kind + i];
          while (bits) {
            const pos = i * 32 + 31 - Math.clz32(bits & -bits);
            this.assign(line.cells[pos], kind + 1, id);
            bits &= bits - 1;
            this.work += 4;
          }
        }
      }
    }
    return this.size === this.grid.length ? SOLVED : STABLE;
  }

  rank(mode: number): number {
    const { candidates, grid, scores, lines, row, col, width, height } = this;
    let n = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell]) continue;
      const y = row[cell], x = col[cell], a = lines[y], b = lines[height + x];
      const nearby = Number(x === 0 || grid[cell - 1] !== 0) +
        Number(x + 1 === width || grid[cell + 1] !== 0) +
        Number(y === 0 || grid[cell - width] !== 0) +
        Number(y + 1 === height || grid[cell + width] !== 0);
      const tight = 64 / a.unknown + 64 / b.unknown;
      const pressure = (a.conflicts / a.unknown + b.conflicts / b.unknown);
      const jitter = ((Math.imul(cell + 1, 0x9e3779b1 ^ Math.imul(mode + 1, 0x3f0253db)) >>> 20) / 4096);
      scores[cell] = tight + 2.1 * nearby + 0.5 * pressure + jitter;
      candidates[n++] = cell;
    }
    candidates.length = n;
    this.work += grid.length + 2 * n;
    candidates.sort((a, b) => scores[b] - scores[a]);
    return n;
  }

  choose(mode: number, depth: number): Choice | number {
    const n = this.rank(mode);
    const count = Math.min(n, depth === 0 ? 512 : mode === 0 ? 12 : mode === 1 ? 24 : 6);
    const start = this.size;
    let bestCell = -1, bestValue = FILLED, bestScore = -1;
    for (let j = 0; j < count; j++) {
      if (this.work >= this.limit) return LIMIT;
      const cell = this.candidates[j];
      const probeBudget = depth === 0 ? 24_000 : 12_000;
      this.assign(cell, FILLED);
      const first = this.propagate(this.work + probeBudget);
      if (first === SOLVED || first === LIMIT) return first;
      if (first === CONFLICT) {
        this.undo(start);
        this.assign(cell, EMPTY);
        return this.propagate();
      }
      const nFilled = this.size - start;
      for (let i = 0; i < nFilled; i++) {
        const item = this.trail[start + i];
        this.trialValues[item] = this.grid[item];
      }
      this.undo(start);
      this.assign(cell, EMPTY);
      const second = this.propagate(this.work + probeBudget);
      if (second === SOLVED || second === LIMIT) return second;
      const nEmpty = this.size - start;
      let shared = 0;
      if (second !== CONFLICT) {
        for (let i = start; i < this.size; i++) {
          const item = this.trail[i], value = this.grid[item];
          if (this.trialValues[item] === value) this.trial[shared++] = (item << 2) | value;
        }
      }
      this.trialValues.fill(0);
      this.work += this.grid.length >>> 3;
      this.undo(start);
      if (second === CONFLICT) {
        this.assign(cell, FILLED);
        return this.propagate();
      }
      if (shared) {
        for (let i = 0; i < shared; i++) this.assign(this.trial[i] >>> 2, this.trial[i] & 3);
        return this.propagate();
      }
      const min = Math.min(nFilled, nEmpty), max = Math.max(nFilled, nEmpty);
      const score = min * 1.5 + max * (mode === 1 ? 1.1 : 0.48);
      if (score > bestScore) {
        bestScore = score;
        bestCell = cell;
        bestValue = mode === 1 ? (nFilled <= nEmpty ? FILLED : EMPTY) :
          nFilled >= nEmpty ? FILLED : EMPTY;
      }
    }
    return bestCell < 0 ? CONFLICT : { cell: bestCell, value: bestValue };
  }

  run(budget: number, mode: number): number {
    this.undo(0);
    this.learning = undefined;
    this.limit = this.work + budget;
    for (let id = 0; id < this.lines.length; id++) this.enqueue(id);
    let status = this.propagate();
    const frames: Frame[] = [];
    for (;;) {
      if (status === SOLVED || status === LIMIT) return status;
      if (status === CONFLICT) {
        while (frames.length && frames[frames.length - 1].triedOther) frames.pop();
        if (!frames.length) return CONFLICT;
        const frame = frames[frames.length - 1];
        this.undo(frame.mark);
        frame.triedOther = true;
        this.assign(frame.cell, 3 - frame.value);
        status = this.propagate();
        continue;
      }
      const choice = this.choose(mode, frames.length);
      if (typeof choice === 'number') {
        status = choice;
        continue;
      }
      this.nodes++;
      frames.push({ ...choice, mark: this.size, triedOther: false });
      this.assign(choice.cell, choice.value);
      status = this.propagate();
    }
  }
}

// Weighted paths through the same line automaton give a soft estimate of
// the likelihood of filling a cell. These estimates only order decisions.
class Beliefs {
  search: Search;
  rowMessages: Float64Array;
  colMessages: Float64Array;
  forward = new Float64Array(97 * 97);
  backward = new Float64Array(97 * 97);
  blockWeight = new Float64Array(97 * 97);
  emptyWeight = new Float64Array(97);
  fillPrefix = new Float64Array(97);
  banned = new Uint8Array(97);
  delta = new Float64Array(97);
  blank = new Float64Array(97);

  constructor(search: Search) {
    this.search = search;
    this.rowMessages = new Float64Array(search.grid.length);
    this.colMessages = new Float64Array(search.grid.length);
  }

  message(line: Line, from: Float64Array, to: Float64Array, initial: boolean): void {
    if (!line.unknown) return;
    const { forward, backward, blockWeight, emptyWeight, fillPrefix, banned, delta, blank } = this;
    const { cells, length, runs, starts, slack } = line;
    const k = runs.length, stride = slack + 1;
    const grid = this.search.grid;
    fillPrefix[0] = 1;
    banned[0] = 0;
    for (let i = 0; i < length; i++) {
      const cell = cells[i], value = grid[cell];
      const probability = value ? 1 : 1 / (1 + Math.exp(-from[cell]));
      emptyWeight[i] = value === FILLED ? 0 : value === EMPTY ? 1 : 1 - probability;
      fillPrefix[i + 1] = fillPrefix[i] * probability;
      banned[i + 1] = banned[i] + Number(value === EMPTY);
    }
    // The last block has no mandatory trailing separator.
    emptyWeight[length] = 1;
    const states = (k + 1) * stride;
    this.search.work += 5 * states + 4 * length;
    forward.fill(0, 0, states);
    forward[0] = 1;
    for (let j = 0; j <= k; j++) {
      const base = j * stride, start = starts[j], len = runs[j] ?? 0;
      for (let s = 0; s <= slack; s++) {
        const p = start + s, end = p + len, idx = base + s;
        const weight = forward[idx];
        if (s < slack) forward[idx + 1] += weight * emptyWeight[p];
        if (j < k) {
          const block = banned[end] === banned[p] ?
            fillPrefix[end] / fillPrefix[p] * (j + 1 < k ? emptyWeight[end] : 1) : 0;
          blockWeight[idx] = block;
          forward[idx + stride] = weight * block;
        }
      }
    }
    const total = forward[states - 1];
    if (!total) return;
    delta.fill(0, 0, length + 1);
    blank.fill(0, 0, length + 1);
    for (let j = k; j >= 0; j--) {
      const base = j * stride, start = starts[j], len = runs[j] ?? 0;
      for (let s = slack; s >= 0; s--) {
        const p = start + s, idx = base + s;
        const skip = s < slack ? emptyWeight[p] * backward[idx + 1] : 0;
        const step = j < k ? blockWeight[idx] * backward[idx + stride] : 0;
        backward[idx] = j === k && s === slack ? 1 : skip + step;
        const factor = forward[idx] / total;
        const fill = factor * step;
        if (fill) {
          delta[p] += fill;
          delta[p + len] -= fill;
          if (j + 1 < k) blank[p + len] += fill;
        }
        blank[p] += factor * skip;
      }
    }
    let cover = 0;
    for (let i = 0; i < length; i++) {
      cover += delta[i];
      const cell = cells[i];
      if (grid[cell]) continue;
      const updated = Math.log(Math.max(1e-12, cover) / Math.max(1e-12, blank[i])) - from[cell];
      const clipped = Math.max(-5, Math.min(5, updated));
      to[cell] = initial ? clipped : 0.52 * clipped + 0.48 * to[cell];
    }
  }

  update(rounds: number, initial: boolean): void {
    const { search, rowMessages, colMessages } = this;
    if (initial) {
      rowMessages.fill(0);
      colMessages.fill(0);
    }
    for (let r = 0; r < rounds; r++) {
      for (let i = 0; i < search.height; i++)
        this.message(search.lines[i], colMessages, rowMessages, initial && r === 0);
      for (let i = search.height; i < search.lines.length; i++)
        this.message(search.lines[i], rowMessages, colMessages, initial && r === 0);
      if (search.work >= search.limit) break;
    }
  }
}

// A clause stores forbidden assignments. A clause is violated when every
// assignment matches the grid, and forces the opposite of its last open one.
class Learning {
  search: Search;
  cursor = 0;
  depth = 0;
  reasonEnd = 0;
  marks: number[] = [0];
  origin: Int32Array;
  order: Int32Array;
  level: Int32Array;
  end: Int32Array;
  phase: Uint8Array;
  seen: Uint8Array;
  activity: Float64Array;
  bump = 1;
  clauses: Int32Array[] = [];
  watches: number[][];
  beliefs: Beliefs;
  lastUpdate = -1;

  constructor(search: Search) {
    this.search = search;
    this.beliefs = new Beliefs(search);
    const n = search.grid.length;
    this.origin = new Int32Array(n);
    this.order = new Int32Array(n);
    this.level = new Int32Array(n);
    this.end = new Int32Array(n);
    this.phase = new Uint8Array(n);
    this.seen = new Uint8Array(n);
    this.activity = new Float64Array(n);
    this.watches = Array.from({ length: 2 * n }, () => []);
  }

  record(cell: number, value: number, reason: number, order: number): void {
    this.order[cell] = order;
    this.level[cell] = this.depth;
    this.origin[cell] = reason;
    this.end[cell] = this.reasonEnd;
    this.phase[cell] = value;
  }

  propagate(): boolean {
    const { search, watches, clauses } = this;
    const base = search.lines.length;
    while (this.cursor < search.size) {
      const cell = search.trail[this.cursor++];
      const lit = (cell << 1) | (search.grid[cell] - 1);
      const watching = watches[lit];
      let j = 0;
      while (j < watching.length) {
        const id = watching[j], clause = clauses[id];
        if (clause[0] === lit) {
          clause[0] = clause[1];
          clause[1] = lit;
        }
        const other = clause[0], value = search.grid[other >>> 1];
        search.work += 4;
        if (value && value !== (other & 1) + 1) {
          j++;
          continue;
        }
        let next = 2;
        while (next < clause.length) {
          const candidate = clause[next];
          if (search.grid[candidate >>> 1] !== (candidate & 1) + 1) break;
          next++;
        }
        search.work += next;
        if (next < clause.length) {
          const replacement = clause[next];
          clause[1] = replacement;
          clause[next] = lit;
          watches[replacement].push(id);
          watching[j] = watching[watching.length - 1];
          watching.pop();
          continue;
        }
        if (value) {
          search.conflict = base + id;
          return false;
        }
        search.assign(other >>> 1, 2 - (other & 1), base + id);
        j++;
      }
    }
    return true;
  }

  analyze(): number[] {
    const { search, level, seen, order } = this;
    const learned = [-1], touched: number[] = [];
    let pending = 0, position = search.size;
    let reason = search.conflict, pivot = -1, before = search.size;
    const add = (cell: number) => {
      const depth = level[cell];
      if (!depth || seen[cell]) return;
      seen[cell] = 1;
      touched.push(cell);
      this.activity[cell] += this.bump;
      if (depth === this.depth) pending++;
      else learned.push((cell << 1) | (search.grid[cell] - 1));
    };
    for (;;) {
      if (reason < search.lines.length) {
        const cells = search.lines[reason].cells;
        search.work += 2 * cells.length;
        for (const cell of cells) {
          if (search.grid[cell] && order[cell] < before) add(cell);
        }
      } else {
        const clause = this.clauses[reason - search.lines.length];
        search.work += 2 * clause.length;
        for (const lit of clause) {
          const cell = lit >>> 1;
          if (cell !== pivot) add(cell);
        }
      }
      do { pivot = search.trail[--position]; } while (!seen[pivot] && position >= 0);
      if (position < 0) return [];
      seen[pivot] = 0;
      pending--;
      if (!pending) break;
      before = this.end[pivot];
      reason = this.origin[pivot];
    }
    learned[0] = (pivot << 1) | (search.grid[pivot] - 1);
    for (const cell of touched) seen[cell] = 0;
    this.bump *= 1.035;
    if (this.bump > 1e10) {
      for (let i = 0; i < this.activity.length; i++) this.activity[i] *= 1e-9;
      this.bump *= 1e-9;
    }
    return learned;
  }

  backjump(learned: number[]): void {
    const { search, level, marks } = this;
    let highest = 0, second = 1;
    for (let i = 1; i < learned.length; i++) {
      const depth = level[learned[i] >>> 1];
      if (depth > highest) {
        highest = depth;
        second = i;
      }
    }
    this.depth = highest;
    search.undo(marks[highest + 1]);
    const lit = learned[0];
    let reason = -1;
    if (learned.length > 1) {
      const next = learned[second];
      learned[second] = learned[1];
      learned[1] = next;
      const id = this.clauses.length;
      this.clauses.push(Int32Array.from(learned));
      this.watches[learned[0]].push(id);
      this.watches[learned[1]].push(id);
      reason = search.lines.length + id;
    }
    search.assign(lit >>> 1, 2 - (lit & 1), reason);
  }

  pick(): Choice {
    const s = this.search;
    const { grid, lines, row, col, width, height } = s;
    if (this.lastUpdate < 0 || (s.nodes - this.lastUpdate >= 24 && this.depth < 140)) {
      this.beliefs.update(this.lastUpdate < 0 ? 8 : 3, this.lastUpdate < 0);
      this.lastUpdate = s.nodes;
    }
    let best = -1, score = -Infinity, value = FILLED;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell]) continue;
      const y = row[cell], x = col[cell], a = lines[y], b = lines[height + x];
      const nearby = Number(x === 0 || grid[cell - 1] !== 0) +
        Number(x + 1 === width || grid[cell + 1] !== 0) +
        Number(y === 0 || grid[cell - width] !== 0) +
        Number(y + 1 === height || grid[cell + width] !== 0);
      const pressure = (a.conflicts / a.unknown + b.conflicts / b.unknown);
      const activity = this.activity[cell] / this.bump;
      const jitter = (Math.imul(cell ^ 0x4c76948e, 0x9e3779b1) >>> 20) / 4096;
      const logOdds = this.beliefs.rowMessages[cell] + this.beliefs.colMessages[cell];
      const confidence = Math.abs(logOdds);
      const rank = 52 / a.unknown + 52 / b.unknown + 1.4 * nearby +
        pressure * 0.3 + Math.log1p(activity) * 3 + jitter + confidence * 3;
      if (rank <= score) continue;
      score = rank;
      best = cell;
      const density = (a.fillTotal - a.filled) / a.unknown + (b.fillTotal - b.filled) / b.unknown;
      value = confidence > 0.08 ? (logOdds >= 0 ? FILLED : EMPTY) : this.phase[cell] || (density >= 1 ? FILLED : EMPTY);
    }
    s.work += grid.length * 2;
    return { cell: best, value };
  }

  run(budget: number): number {
    const s = this.search;
    s.undo(0);
    s.learning = this;
    s.limit = s.work + budget;
    for (let i = 0; i < s.lines.length; i++) s.enqueue(i);
    let restart = 160, sinceRestart = 0;
    for (;;) {
      const status = s.propagate();
      if (status === SOLVED || status === LIMIT || s.work >= s.limit)
        return status === SOLVED ? SOLVED : LIMIT;
      if (status === CONFLICT) {
        if (!this.depth) return CONFLICT;
        const learned = this.analyze();
        if (!learned.length) return CONFLICT;
        this.backjump(learned);
        sinceRestart++;
        continue;
      }
      if (this.depth && sinceRestart >= restart) {
        s.undo(this.marks[1]);
        this.depth = 0;
        sinceRestart = 0;
        restart += 32;
      } else {
        const choice = this.pick();
        this.marks[++this.depth] = s.size;
        s.nodes++;
        s.assign(choice.cell, choice.value);
      }
    }
  }
}

function format(grid: Uint8Array, width: number, height: number): string {
  let result = '';
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) result += grid[y * width + x] === FILLED ? '#' : '.';
    result += '\n';
  }
  return result;
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(input).sort()) {
  const lines = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trimEnd().split(/\r?\n/);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clues = lines.slice(1).map(line => line.trim().split(/\s+/).map(Number).filter(n => n > 0));
  const search = new Search(width, height, clues.slice(0, height), clues.slice(height));
  // Puzzles in the same size class get the same fixed work budgets.
  // Each cost includes line states, propagation and search overhead.
  if (Math.max(width, height) > 50) {
    const status = new Learning(search).run(225_000_000);
    if (status === LIMIT) search.run(10_000_000, 0);
  } else {
    let status = search.run(24_000_000, 0);
    if (status === LIMIT) status = new Learning(search).run(30_000_000);
    if (status === LIMIT) search.run(12_000_000, 1);
  }
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), format(search.grid, width, height));
}
