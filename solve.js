// A faster drop-in for makefun-diff 1.0.0 (make.fun's own line diff, MIT, derived from
// jsdiff 9.0.0). run(input) returns exactly makefun-diff's patch of { old, new }, as one
// JSON string, for every input — same lines, same edit script, same patch.
//
// How it stays identical: it replays makefun-diff's own rule, not a shorter or different
// diff. Lines are cut after every "\n" (a "\r" is part of its line); a last line with no
// "\n" is a line too. The common prefix is kept, then the common suffix of what is left.
// Between them, Myers's greedy search from the first lines: for d = 0, 1, 2, ... edits and
// each diagonal k = x - y from -d to d in steps of 2, the furthest point a path of d edits
// reaches on k is one old line past the furthest (d-1)-point on diagonal k - 1 (a deletion)
// or one new line past the furthest (d-1)-point on diagonal k + 1 (an insertion), whichever
// lies further into the old text, and the deletion when both reach the same point; a move
// past the end of either text is no candidate, no edge diagonal is pruned, and every run of
// lines equal in both is followed as far as it goes. The first path to reach both ends is
// the script. The patch is then built exactly as makefun-diff builds it (header line,
// hunks of up to 3 kept lines around each change run, runs at most 6 kept lines apart
// sharing a hunk, deletions before insertions, "%" after a line with no newline).
//
// How it is faster: makefun-diff builds one path object (plus a linked list of run
// components) per (d, k) cell — millions of small objects per case. This module instead
// interns each distinct line once to a small integer id (line equality becomes one integer
// compare), and runs Myers over a single flat Int32Array of furthest-x values, one entry
// per (d, k), packed triangularly, with no allocation inside the search. The path is then
// recovered by walking the stored table backwards, replaying the same tie-break and the
// same end-of-text guards the forward search used, so the recovered script is the very
// path the forward search found.
//
// The flat table is a reusable scratch buffer: every entry a new case reads was written
// by that same case (each row is fully written before the next row reads it), so no
// answer, line, or result is ever carried from one case to the next.

/** The patch's first word. */
export const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
export const CONTEXT = 3;

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const parts = text.split('\n');
  const lines = [];
  const last = parts.length - 1;
  for (let i = 0; i < last; i++) lines.push(parts[i] + '\n');
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? op + line : op + line + '\n%\n';
}

// ---------------------------------------------------------------- scratch table
//
// V[d][t], t = 0..d (diagonal k = 2t - d), holds the furthest old position x reached on
// that diagonal after d edits and its snake, stored as x + 1 so that 0 means "no path".
// Rows are packed triangularly: row d starts at d * (d + 1) / 2 and holds d + 1 entries.

let vBuf = new Int32Array(1 << 20);
let vCap = vBuf.length;

/** Grow the scratch table to hold at least n entries, keeping what it already holds. */
function ensureV(n) {
  if (n <= vCap) return;
  let c = vCap;
  while (c < n) c *= 2;
  const next = new Int32Array(c);
  next.set(vBuf);
  vBuf = next;
  vCap = c;
}

/** Row d's first index in the packed table. */
function rowBase(d) {
  return (d * (d + 1)) / 2;
}

// ---------------------------------------------------------------- Myers's search

/**
 * The runs of the edit script of a into b: [{ kind, count }], in order, kinds KEEP /
 * DELETE / INSERT. a and b are Int32Arrays of interned line ids, lengths n and m.
 * Replays makefun-diff's greedy search exactly, then walks the stored table back.
 */
function editRuns(a, b, n, m) {
  // a and b are Int32Arrays of interned line ids, lengths n and m, each carrying one
  // extra slot past its end: a[n] = -1 and b[m] = -2, two values no real line id (all
  // >= 0) ever takes. A snake therefore ends by itself — a[n] equals no new line and
  // b[m] equals no old line — so its loop needs no bounds checks.
  // d = 0: the snake from (0, 0), diagonal k = 0.
  let x = 0;
  let y = 0;
  while (a[x] === b[y]) {
    x++;
    y++;
  }
  ensureV(1);
  vBuf[0] = x + 1;
  if (x === n && y === m) return x > 0 ? [{ kind: KEEP, count: x }] : [];

  let D = -1;
  let kf = 0;
  for (let d = 1; d <= n + m; d++) {
    ensureV(rowBase(d) + d + 1);
    const V = vBuf;
    const base = rowBase(d);
    const prevBase = rowBase(d - 1);
    let found = false;
    // t = 0, diagonal k = -d: insertion only (no diagonal k - 1 at row d - 1).
    {
      const s2 = V[prevBase];
      let xx = -1;
      if (s2 !== 0 && s2 <= m - d + 1) {
        xx = s2 - 1;
        let yy = xx + d;
        while (a[xx] === b[yy]) {
          xx++;
          yy++;
        }
      }
      V[base] = xx + 1;
      if (xx === n && xx + d === m) {
        D = d;
        kf = -d;
        break;
      }
    }
    // Middle diagonals t = 1..d - 1: both candidates exist. k and the insertion
    // guard's limit (m + k + 1) move by 2 per step; the two predecessor reads walk
    // the previous row one entry per step.
    let k = -d + 2;
    let addLim = m + k + 1;
    let r1 = prevBase;
    let r2 = prevBase + 1;
    let w = base + 1;
    for (; w < base + d; k += 2, addLim += 2, r1++, r2++, w++) {
      const s1 = V[r1];
      const s2 = V[r2];
      // A move past the end of either text is no candidate: a deletion needs an old
      // line left (x_prev < n, i.e. s1 <= n), an insertion a new line left
      // (y_prev < m, i.e. s2 <= m + k + 1).
      const canRemove = s1 !== 0 && s1 <= n;
      const canAdd = s2 !== 0 && s2 <= addLim;
      if (!canRemove && !canAdd) {
        V[w] = 0;
        continue;
      }
      // makefun-diff's tie-break: the candidate further into the old text, and the
      // deletion when both reach one point. byDeletion = x_prev + 1 = s1,
      // byInsertion = x_prev2 = s2 - 1.
      let xx = canRemove && (!canAdd || s1 >= s2 - 1) ? s1 : s2 - 1;
      let yy = xx - k;
      // Follow every run of lines equal in both as far as it goes (nearly always
      // length 0 here: the first compare below is the whole snake).
      while (a[xx] === b[yy]) {
        xx++;
        yy++;
      }
      V[w] = xx + 1;
      if (xx === n && yy === m) {
        D = d;
        kf = k;
        found = true;
        break;
      }
    }
    if (found) break;
    // t = d, diagonal k = d: deletion only (no diagonal k + 1 at row d - 1).
    {
      const s1 = V[prevBase + d - 1];
      let xx = -1;
      if (s1 !== 0 && s1 <= n) {
        xx = s1;
        let yy = xx - d;
        while (a[xx] === b[yy]) {
          xx++;
          yy++;
        }
      }
      V[base + d] = xx + 1;
      if (xx === n && xx - d === m) {
        D = d;
        kf = d;
        break;
      }
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Walk the stored table back from (n, m) at (D, kf), replaying the same choice the
  // forward search made at each step, to recover the very path it found.
  const rev = [];
  const pushRev = (kind, count) => {
    if (count <= 0) return;
    const last = rev[rev.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else rev.push({ kind, count });
  };
  x = n;
  y = m;
  let d = D;
  let k = kf;
  while (d > 0) {
    const prevBase = rowBase(d - 1);
    const t = (k + d) >> 1;
    const s1 = t > 0 ? vBuf[prevBase + t - 1] : 0;
    const s2 = t < d ? vBuf[prevBase + t] : 0;
    const canRemove = s1 !== 0 && s1 - 1 < n;
    const canAdd = s2 !== 0 && s2 - 1 - (k + 1) < m;
    if (!canRemove && !canAdd) throw new Error('makefun-diff: the backtrack ended without a move');
    const del = canRemove && (!canAdd || s1 >= s2 - 1);
    let x0;
    let y0;
    if (del) {
      x0 = s1;
      y0 = s1 - 1 - (k - 1);
    } else {
      x0 = s2 - 1;
      y0 = s2 - 1 - (k + 1) + 1;
    }
    pushRev(KEEP, x - x0);
    pushRev(del ? DELETE : INSERT, 1);
    if (del) {
      x = x0 - 1;
      y = y0;
      k = k - 1;
    } else {
      x = x0;
      y = y0 - 1;
      k = k + 1;
    }
    d--;
  }
  // The d = 0 snake, from (0, 0) to (x, y).
  pushRev(KEEP, x);
  rev.reverse();
  return rev;
}

// ---------------------------------------------------------------- the patch

/** make.fun's own patch of input.old into input.new, as one JSON string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const aLines = tokenize(input.old);
  const bLines = tokenize(input.new);
  const n = aLines.length;
  const m = bLines.length;

  // Intern each distinct line once to a small integer id, shared by both texts, so
  // line equality is one integer compare. The map is per case: nothing is shared
  // between cases.
  const ids = new Map();
  const intern = (lines) => {
    const out = new Int32Array(lines.length);
    for (let i = 0; i < lines.length; i++) {
      const s = lines[i];
      let id = ids.get(s);
      if (id === undefined) {
        id = ids.size;
        ids.set(s, id);
      }
      out[i] = id;
    }
    return out;
  };
  const a = intern(aLines);
  const b = intern(bLines);

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  };
  pushRun(KEEP, prefix);
  // The search runs on copies of the trimmed middle, each with its sentinel past
  // its end (see editRuns): the copy costs one pass over the middle and keeps the
  // snake loop free of bounds checks.
  const midN = n - prefix - suffix;
  const midM = m - prefix - suffix;
  const midA = new Int32Array(midN + 1);
  midA.set(a.subarray(prefix, n - suffix));
  midA[midN] = -1;
  const midB = new Int32Array(midM + 1);
  midB.set(b.subarray(prefix, m - suffix));
  midB[midM] = -2;
  for (const r of editRuns(midA, midB, midN, midM)) pushRun(r.kind, r.count);
  pushRun(KEEP, suffix);

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', aLines[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aLines[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bLines[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aLines[at]));
  }
  return out.join('');
}
