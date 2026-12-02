// Nonogram solver entry: line propagation to a fixed point, cell probing at the root,
// then depth-first search with line propagation. All budgeting is by counted work
// (cells visited by line solves), never by time, so two runs produce identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

class Engine {
  W: number;
  H: number;
  rows: Int32Array[];
  cols: Int32Array[];
  cells: Uint8Array;
  rowUnk: Int32Array;
  colUnk: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  prefE: Int32Array;
  diff: Int32Array;
  canEmpty: Uint8Array;
  outBuf: Uint8Array;
  trailCell: Int32Array;
  trailPrev: Uint8Array;
  trailLen: number;
  q: Int32Array;
  inQ: Uint8Array;
  qh: number;
  qt: number;
  work: number;
  budget: number;
  overBudget: boolean;
  seen: Uint8Array;
  seenVal: Uint8Array;

  constructor(p: Puzzle) {
    const W = p.width, H = p.height;
    this.W = W;
    this.H = H;
    this.rows = p.rows.map((c) => Int32Array.from(c));
    this.cols = p.cols.map((c) => Int32Array.from(c));
    this.cells = new Uint8Array(W * H);
    this.rowUnk = new Int32Array(H).fill(W);
    this.colUnk = new Int32Array(W).fill(H);
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    const maxL = Math.max(W, H);
    const dp = (maxK + 1) * (maxL + 2) + 8;
    this.fwd = new Uint8Array(dp);
    this.bwd = new Uint8Array(dp);
    this.prefE = new Int32Array(maxL + 2);
    this.diff = new Int32Array(maxL + 2);
    this.canEmpty = new Uint8Array(maxL + 2);
    this.outBuf = new Uint8Array(maxL + 2);
    this.trailCell = new Int32Array(W * H * 2 + 16);
    this.trailPrev = new Uint8Array(W * H * 2 + 16);
    this.trailLen = 0;
    this.q = new Int32Array(H + W + 1);
    this.inQ = new Uint8Array(H + W + 1);
    this.qh = 0;
    this.qt = 0;
    this.work = 0;
    this.budget = Infinity;
    this.overBudget = false;
    this.seen = new Uint8Array(W * H);
    this.seenVal = new Uint8Array(W * H);
  }

  // Line solving: mark cells that every consistent placement agrees on. False on contradiction.
  lineSolve(start: number, stride: number, L: number, clue: Int32Array): boolean {
    const cells = this.cells;
    const k = clue.length;
    const W2 = L + 2;
    const fwd = this.fwd, bwd = this.bwd, prefE = this.prefE, diff = this.diff;
    const canE = this.canEmpty, out = this.outBuf;
    prefE[0] = 0;
    for (let i = 0; i < L; i++) prefE[i + 1] = prefE[i] + (cells[start + i * stride] === EMPTY ? 1 : 0);
    fwd[0] = 1;
    for (let i = 1; i <= L; i++) fwd[i] = cells[start + (i - 1) * stride] !== FILLED ? fwd[i - 1] : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W2, pbase = (j - 1) * W2;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = cells[start + (i - 1) * stride] !== FILLED ? fwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && prefE[i] === prefE[s]) {
          if (j === 1) { if (fwd[s]) v = 1; }
          else if (s >= 1 && cells[start + (s - 1) * stride] !== FILLED && fwd[pbase + s - 1]) v = 1;
        }
        fwd[base + i] = v;
      }
    }
    if (!fwd[k * W2 + L]) return false;
    bwd[k * W2 + L] = 1;
    for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = cells[start + i * stride] !== FILLED ? bwd[k * W2 + i + 1] : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, nbase = (j + 1) * W2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = cells[start + i * stride] !== FILLED ? bwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && prefE[e] === prefE[i]) {
          if (j === k - 1) { if (bwd[nbase + e]) v = 1; }
          else if (e < L && cells[start + e * stride] !== FILLED && bwd[nbase + e + 1]) v = 1;
        }
        bwd[base + i] = v;
      }
    }
    for (let c = 0; c < L; c++) {
      if (cells[start + c * stride] === FILLED) { canE[c] = 0; continue; }
      let ok = 0;
      for (let j = 0; j <= k; j++) if (fwd[j * W2 + c] && bwd[j * W2 + c + 1]) { ok = 1; break; }
      canE[c] = ok;
    }
    for (let c = 0; c <= L; c++) diff[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j], base = j * W2, nbase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (prefE[s + len] !== prefE[s]) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && cells[start + (s - 1) * stride] !== FILLED && fwd[base + s - 1];
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[nbase + e] : e < L && cells[start + e * stride] !== FILLED && bwd[nbase + e + 1];
        if (!right) continue;
        diff[s]++; diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const f = run > 0, e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  enqueue(line: number): void {
    if (!this.inQ[line]) { this.inQ[line] = 1; this.q[this.qt] = line; this.qt = (this.qt + 1) % this.q.length; }
  }

  clearQ(): void {
    const cap = this.q.length;
    while (this.qh !== this.qt) { this.inQ[this.q[this.qh]] = 0; this.qh = (this.qh + 1) % cap; }
  }

  applyLine(line: number): boolean {
    const H = this.H, W = this.W, cells = this.cells;
    const isRow = line < H;
    const idx = isRow ? line : line - H;
    const L = isRow ? W : H;
    const stride = isRow ? 1 : W;
    const start = isRow ? idx * W : idx;
    const unk = isRow ? this.rowUnk[idx] : this.colUnk[idx];
    if (unk === 0) return true;
    this.work += L;
    const clue = isRow ? this.rows[idx] : this.cols[idx];
    if (!this.lineSolve(start, stride, L, clue)) return false;
    const out = this.outBuf;
    for (let i = 0; i < L; i++) {
      const v = out[i], ci = start + i * stride, cur = cells[ci];
      if (v !== cur) {
        cells[ci] = v;
        this.trailCell[this.trailLen] = ci;
        this.trailPrev[this.trailLen] = cur;
        this.trailLen++;
        if (isRow) {
          if (cur === UNKNOWN) { this.rowUnk[idx]--; this.colUnk[i]--; }
          else if (v === UNKNOWN) { this.rowUnk[idx]++; this.colUnk[i]++; }
        } else {
          if (cur === UNKNOWN) { this.colUnk[idx]--; this.rowUnk[i]--; }
          else if (v === UNKNOWN) { this.colUnk[idx]++; this.rowUnk[i]++; }
        }
        this.enqueue(isRow ? H + i : i);
      }
    }
    return true;
  }

  propagate(): boolean {
    while (this.qh !== this.qt) {
      const line = this.q[this.qh];
      this.qh = (this.qh + 1) % this.q.length;
      this.inQ[line] = 0;
      if (!this.applyLine(line)) { this.clearQ(); return false; }
      if (this.work > this.budget) { this.clearQ(); this.overBudget = true; return false; }
    }
    return true;
  }

  undoTo(mark: number): void {
    const W = this.W;
    while (this.trailLen > mark) {
      this.trailLen--;
      const ci = this.trailCell[this.trailLen], prev = this.trailPrev[this.trailLen];
      const cur = this.cells[ci];
      const y = (ci / W) | 0, x = ci % W;
      if (prev === UNKNOWN && cur !== UNKNOWN) { this.rowUnk[y]++; this.colUnk[x]++; }
      else if (prev !== UNKNOWN && cur === UNKNOWN) { this.rowUnk[y]--; this.colUnk[x]--; }
      this.cells[ci] = prev;
    }
    this.clearQ();
  }

  assign(ci: number, v: number): void {
    const W = this.W, H = this.H;
    const y = (ci / W) | 0, x = ci % W;
    this.cells[ci] = v;
    this.trailCell[this.trailLen] = ci;
    this.trailPrev[this.trailLen] = UNKNOWN;
    this.trailLen++;
    this.rowUnk[y]--;
    this.colUnk[x]--;
    this.enqueue(y);
    this.enqueue(H + x);
  }

  allUnknown(): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] === UNKNOWN) out.push(i);
    return out;
  }

  // Cell probing: try each unknown cell both ways; a value that contradicts is ruled out,
  // and values both trials agree on are fixed. Repeat until nothing moves.
  probeCells(list: number[]): boolean {
    const W = this.W, H = this.H, cells = this.cells;
    const seen = this.seen, seenVal = this.seenVal;
    let changed = true;
    while (changed) {
      changed = false;
      for (let qi = 0; qi < list.length; qi++) {
        const ci = list[qi];
        if (cells[ci] !== UNKNOWN) continue;
        const y = (ci / W) | 0, x = ci % W;
        const mark = this.trailLen;
        let forced = 0;
        this.assign(ci, FILLED);
        const okA = this.propagate();
        if (okA) for (let t = mark + 1; t < this.trailLen; t++) { const c = this.trailCell[t]; seen[c] = 1; seenVal[c] = cells[c]; }
        this.undoTo(mark);
        if (this.overBudget) { for (let t = 0; t < seen.length; t++) seen[t] = 0; return false; }
        if (!okA) forced = EMPTY;
        else {
          this.assign(ci, EMPTY);
          const okB = this.propagate();
          if (okB) for (let t = mark + 1; t < this.trailLen; t++) { const c = this.trailCell[t]; if (seen[c] === 1 && seenVal[c] === cells[c]) seen[c] = 3; }
          this.undoTo(mark);
          if (this.overBudget) { for (let t = 0; t < seen.length; t++) seen[t] = 0; return false; }
          if (!okB) forced = FILLED;
        }
        if (forced) {
          this.assign(ci, forced);
          if (!this.propagate()) { for (let t = 0; t < seen.length; t++) seen[t] = 0; return false; }
          changed = true;
          for (let t = 0; t < seen.length; t++) seen[t] = 0;
        } else {
          let any = false;
          for (let c = 0; c < seen.length; c++) {
            if (seen[c] === 3 && cells[c] === UNKNOWN) { this.assign(c, seenVal[c]); any = true; }
            seen[c] = 0;
          }
          if (any) { changed = true; if (!this.propagate()) return false; }
          if (this.overBudget) return false;
        }
      }
    }
    return true;
  }

  // Branch on the first unknown cell of the line with the fewest unknown cells.
  chooseCell(): number {
    const W = this.W, H = this.H, cells = this.cells;
    let best = -1, bestUnk = Infinity;
    for (let y = 0; y < H; y++) { const u = this.rowUnk[y]; if (u > 0 && u < bestUnk) { bestUnk = u; best = y; } }
    for (let x = 0; x < W; x++) { const u = this.colUnk[x]; if (u > 0 && u < bestUnk) { bestUnk = u; best = H + x; } }
    if (best < 0) return -1;
    const isRow = best < H, idx = isRow ? best : best - H;
    const L = isRow ? W : H, stride = isRow ? 1 : W, start = isRow ? idx * W : idx;
    for (let i = 0; i < L; i++) { const ci = start + i * stride; if (cells[ci] === UNKNOWN) return ci; }
    return -1;
  }

  dfs(d: number): boolean {
    if (this.overBudget) return false;
    const cell = this.chooseCell();
    if (cell < 0) return true;
    const W = this.W, H = this.H;
    const y = (cell / W) | 0, x = cell % W;
    const mark = this.trailLen;
    for (let t = 0; t < 2; t++) {
      const v = t === 0 ? FILLED : EMPTY;
      this.assign(cell, v);
      if (this.propagate() && this.dfs(d + 1)) return true;
      this.undoTo(mark);
      if (this.overBudget) return false;
    }
    return false;
  }

  search(): boolean {
    this.overBudget = false;
    for (let y = 0; y < this.H; y++) this.enqueue(y);
    for (let x = 0; x < this.W; x++) this.enqueue(this.H + x);
    if (!this.propagate()) return false;
    return this.dfs(0);
  }
}

// Work caps, counted in cells visited by line solves. The 60-70 tier is not solved by
// this search at any budget tried (50M still failed on a practice instance), so it gets
// a small cap to bound the wall; the 40-50 tier gets the most, since that is where extra
// search has actually paid off. The global cap bounds the worst case for a whole set.
function workCap(w: number, h: number): number {
  const area = w * h;
  if (area >= 3500) return 3000000;
  if (area >= 1500) return 10000000;
  return 3000000;
}
const GLOBAL_WORK = 30000000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let globalLeft = GLOBAL_WORK;

for (const id of readdirSync(I).sort()) {
  let text: string;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue; // not an instance directory
  }
  const puzzle = parsePuzzle(text);
  const e = new Engine(puzzle);

  // Initial line solving is cheap and bounded; run it without a work cap.
  e.budget = Infinity;
  for (let y = 0; y < e.H; y++) e.enqueue(y);
  for (let x = 0; x < e.W; x++) e.enqueue(e.H + x);
  const consistent = e.propagate();
  const fallback = e.cells.slice();

  let solved = false;
  if (consistent) {
    const cap = Math.min(workCap(e.W, e.H), globalLeft);
    if (cap > 0) {
      e.work = 0;
      e.budget = cap;
      if (e.probeCells(e.allUnknown()) && !e.overBudget) solved = e.dfs(0);
      globalLeft -= e.work;
    }
  }
  if (!solved) e.cells = fallback;

  const W = e.W, H = e.H, cells = e.cells;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += cells[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
