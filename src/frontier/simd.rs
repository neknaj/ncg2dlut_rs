//! Evaluate sixteen independent 4-input/4-output LUTs in parallel.
//! Repeated groups share a palette. For high-entropy layouts the same
//! transpose is computed in registers while reading the original LUTs.

use super::{E, N, S, W, evaluate};
use std::arch::wasm32::*;
use std::collections::HashMap;

const LANES: usize = 16;
const MAX_GROUPS: usize = 4096;
type Group = [v128; 8];

#[derive(Default)]
pub(super) enum Scan {
    #[default]
    Cold,
    Pending,
    Scalar,
    Packed(Plan),
}

enum Tables {
    Affine(Vec<Affine>),
    General(Vec<Group>),
}

struct Palette {
    tables: Tables,
    indices: Vec<u16>,
    body_len: usize,
}

// The two state buffers can also hold the two phases of a closed orbit.
// Only adjacent dense states produced under the same inputs are eligible.
enum History {
    Missing,
    // Try the most recent mismatch first, even when it is near the end.
    Candidate(usize),
    // Row summaries paired with the state in the other buffer.
    Alternating(Vec<u8>),
}

pub(super) struct Plan {
    palette: Option<Palette>,
    tail_mask: v128,
    next: Vec<u8>,
    active_rows: Vec<u8>,
    history: History,
    retry: u8,
}

// A single busy tick is common on startup, even on a quiet board.
// Construct tables only when the scheduler requests another full scan.
impl Scan {
    pub(super) fn input_changed(&mut self) {
        if let Self::Packed(plan) = self {
            plan.history = History::Missing;
        }
    }

    pub(super) fn repeats_after_two(&self) -> bool {
        matches!(self, Self::Packed(plan) if matches!(plan.history, History::Alternating(_)))
    }

    pub(super) fn active_rows(&self) -> Option<&[u8]> {
        match self {
            Self::Packed(plan) => Some(&plan.active_rows),
            _ => None,
        }
    }

    pub(super) fn step(
        &mut self,
        width: usize,
        luts: &[u64],
        state: &mut Vec<u8>,
        scan_limit: usize,
    ) -> Option<(usize, &[u8])> {
        match self {
            Self::Cold => {
                *self = Self::Pending;
                return None;
            }
            Self::Pending => {
                *self = Plan::compile(width, luts, state.len()).map_or(Self::Scalar, Self::Packed);
            }
            Self::Scalar => return None,
            Self::Packed(_) => {}
        }
        let Self::Packed(plan) = self else {
            return None;
        };
        // In a changing circuit the first mismatch may move. Space probes
        // apart so that even a late mismatch does not repeat a full scan
        // each tick. This cooldown survives sparse steps and input pulses.
        if plan.retry != 0 {
            plan.retry -= 1;
        } else if let History::Candidate(index) = plan.history {
            plan.history = match plan.first_mismatch(width, luts, state, index) {
                Some(i) => {
                    plan.retry = 127;
                    History::Candidate(i)
                }
                None => History::Alternating(
                    plan.next
                        .chunks_exact(width + 2)
                        .skip(1)
                        .take(luts.len() / width)
                        .map(|row| u8::from(row_active(&row[1..=width])))
                        .collect(),
                ),
            };
        }
        let changed = if let History::Alternating(rows) = &mut plan.history {
            // Both transitions flip exactly the same set of output bits.
            std::mem::swap(&mut plan.active_rows, rows);
            scan_limit + 1
        } else {
            let changed = plan.advance(width, luts, state, scan_limit);
            if changed <= scan_limit {
                // The sparse scheduler can modify a single buffer in place.
                plan.history = History::Missing;
            } else if let History::Missing = plan.history {
                plan.history = History::Candidate(0);
            }
            changed
        };
        std::mem::swap(state, &mut plan.next);
        Some((changed, &plan.next))
    }
}

#[inline]
fn load(bytes: &[u8]) -> v128 {
    let bytes = &bytes[..LANES];
    // SAFETY: the slice contains 16 bytes, and v128_load permits byte alignment.
    unsafe { v128_load(bytes.as_ptr().cast()) }
}

pub(super) fn row_active(row: &[u8]) -> bool {
    let (blocks, tail) = row.as_chunks::<64>();
    for block in blocks {
        let a = v128_or(load(block), load(&block[16..]));
        let b = v128_or(load(&block[32..]), load(&block[48..]));
        if v128_any_true(v128_or(a, b)) {
            return true;
        }
    }
    tail.iter().any(|&v| v != 0)
}

#[inline]
fn store(bytes: &mut [u8], value: v128) {
    let bytes = &mut bytes[..LANES];
    // SAFETY: the slice owns 16 writable bytes. The store allows byte alignment.
    unsafe { v128_store(bytes.as_mut_ptr().cast(), value) }
}

// Table i holds the output nibbles for input 2i and 2i+1 in each lane.
#[inline]
fn transpose(tables: &[u64; LANES]) -> Group {
    // Each interleave rotates a 7-bit byte index left once. Four rounds
    // map [cell:4 | byte:3] to [byte:3 | cell:4].
    let mut v: Group = std::array::from_fn(|i| u64x2(tables[2 * i], tables[2 * i + 1]));
    for _ in 0..4 {
        let src = v;
        for i in 0..4 {
            let (a, b) = (src[i], src[i + 4]);
            v[2 * i] =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b);
            v[2 * i + 1] =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b);
        }
    }
    v
}

#[inline]
fn select(tables: &Group, above: v128, right: v128, below: v128, left: v128) -> v128 {
    let mask = |v, bit| u8x16_ne(v128_and(v, u8x16_splat(bit)), u8x16_splat(0));
    let n = mask(above, S);
    let e = mask(right, W);
    let s = mask(below, N);
    let w = mask(left, E);
    let pair = |i: usize| v128_bitselect(tables[i + 1], tables[i], e);
    let half = |i: usize| v128_bitselect(pair(i + 2), pair(i), s);
    let byte = v128_bitselect(half(4), half(0), w);
    // The final mask also removes bits shifted across the byte boundary.
    v128_and(v128_bitselect(u16x8_shr(byte, 4), byte, n), u8x16_splat(15))
}

// Each lane has its own 4-output function. For an affine function the
// effect of toggling one input bit is independent of the other three.
// Use an affine form only if it reproduces all 16 entries in every lane.
struct Affine {
    base: v128,
    delta: [v128; 4],
}

impl Affine {
    fn compile(group: &Group) -> Option<Self> {
        let value = |i: usize| {
            let pair = group[i / 2];
            let output = if i & 1 == 0 { pair } else { u16x8_shr(pair, 4) };
            v128_and(output, u8x16_splat(15))
        };
        let base = value(0);
        let delta = std::array::from_fn(|bit| v128_xor(base, value(1 << bit)));
        for input in 1..16 {
            let mut expected = base;
            for (bit, &coefficient) in delta.iter().enumerate() {
                if input & (1 << bit) != 0 {
                    expected = v128_xor(expected, coefficient);
                }
            }
            if v128_any_true(v128_xor(expected, value(input))) {
                return None;
            }
        }
        Some(Self { base, delta })
    }
}

trait Block {
    fn apply(&self, above: v128, right: v128, below: v128, left: v128) -> v128;
}

impl<T: Block> Block for &T {
    #[inline]
    fn apply(&self, above: v128, right: v128, below: v128, left: v128) -> v128 {
        (**self).apply(above, right, below, left)
    }
}

impl Block for Affine {
    #[inline]
    fn apply(&self, above: v128, right: v128, below: v128, left: v128) -> v128 {
        let term = |input, bit, coefficient| {
            let absent = u8x16_eq(v128_and(input, u8x16_splat(bit)), u8x16_splat(0));
            v128_andnot(coefficient, absent)
        };
        let ns = v128_xor(term(above, S, self.delta[0]), term(below, N, self.delta[2]));
        let ew = v128_xor(term(right, W, self.delta[1]), term(left, E, self.delta[3]));
        v128_xor(self.base, v128_xor(ns, ew))
    }
}

impl Block for Group {
    #[inline]
    fn apply(&self, above: v128, right: v128, below: v128, left: v128) -> v128 {
        select(self, above, right, below, left)
    }
}

#[inline]
fn count_edges(diff: v128) -> usize {
    (i64x2_extract_lane::<0>(diff).count_ones() + i64x2_extract_lane::<1>(diff).count_ones())
        as usize
}

// Once the scheduler has enough changes to select another dense tick,
// the remaining rows need only compute the new state.
#[inline]
fn advance_row<const COUNT: bool>(
    blocks: impl Iterator<Item = impl Block>,
    above: &[u8],
    row: &[u8],
    below: &[u8],
    dst: &mut [u8],
) -> (usize, v128) {
    let mut changed = 0;
    let mut outputs = i8x16_splat(0);
    // Prove the slice width once per row. Each iterator yields a
    // complete group of 16 cells, with the horizontal inputs offset by
    // one byte on either side. The caller handles the partial group.
    let north = above.as_chunks::<LANES>().0;
    let east = row[2..].as_chunks::<LANES>().0;
    let south = below.as_chunks::<LANES>().0;
    let west = row.as_chunks::<LANES>().0;
    let current = row[1..].as_chunks::<LANES>().0;
    let target = dst[1..].as_chunks_mut::<LANES>().0;
    let vertical = north.iter().zip(south);
    let horizontal = east.iter().zip(west);
    let cells = current.iter().zip(target);
    for (((n, s), (e, w)), ((old, dst), tables)) in vertical.zip(horizontal).zip(cells.zip(blocks))
    {
        let new = tables.apply(load(n), load(e), load(s), load(w));
        if COUNT {
            let diff = v128_xor(new, load(old));
            changed += count_edges(diff);
        }
        // Only the presence of a HIGH output matters for the overview.
        // Reduce once per row, keeping the accumulator in a vector register.
        outputs = v128_or(outputs, new);
        store(dst, new);
    }
    (changed, outputs)
}

impl Palette {
    fn build(width: usize, luts: &[u64]) -> Option<Self> {
        let rows = luts.chunks_exact(width);
        let body_len = (width / LANES) * rows.len();
        // A single remaining cell costs less as a scalar than as 16 lanes.
        let tails = if width % LANES > 1 { rows.len() } else { 0 };
        let mut indices = Vec::new();
        indices.try_reserve_exact(body_len + tails).ok()?;
        let mut groups = Vec::new();
        let mut cache = HashMap::new();
        let mut previous = None;
        // Intern complete blocks first. A large variety of tails must not
        // evict a row body that already fits in the palette.
        let body = rows.clone().flat_map(|row| row.as_chunks::<LANES>().0);
        let ends = rows
            .take(tails)
            .map(|row| row.last_chunk::<LANES>().unwrap());
        for tables in body.chain(ends) {
            if let Some((last, id)) = previous
                && last == tables
            {
                indices.push(id);
                continue;
            }
            let id = if let Some(&id) = cache.get(tables) {
                id
            } else {
                if groups.len() == MAX_GROUPS {
                    if indices.len() < body_len {
                        return None;
                    }
                    indices.truncate(body_len);
                    break;
                }
                let id = groups.len() as u16;
                groups.push(transpose(tables));
                cache.insert(tables, id);
                id
            };
            previous = Some((tables, id));
            indices.push(id);
        }
        // Choose one representation for the whole palette. The per-block
        // loop is monomorphized, with no dispatch on individual indices.
        let tables = match groups
            .iter()
            .map(Affine::compile)
            .collect::<Option<Vec<_>>>()
        {
            Some(compact) => Tables::Affine(compact),
            None => Tables::General(groups),
        };
        Some(Self {
            tables,
            indices,
            body_len,
        })
    }
}

impl Plan {
    fn compile(width: usize, luts: &[u64], len: usize) -> Option<Self> {
        if width < LANES {
            return None;
        }
        let mut next = Vec::new();
        next.try_reserve_exact(len).ok()?;
        next.resize(len, 0);
        // The final vector ends at the right edge of the row. Only its
        // previously unprocessed suffix contributes to the change count.
        let mut mask = [u8::MAX; LANES];
        mask[..LANES - width % LANES].fill(0);
        Some(Self {
            palette: Palette::build(width, luts),
            history: History::Missing,
            retry: 0,
            active_rows: vec![0; luts.len() / width],
            tail_mask: load(&mask),
            next,
        })
    }

    // Confirm F(current) == previous before reusing the previous buffer.
    // This probe is independent of the SIMD layout and covers the row tails.
    fn first_mismatch(
        &self,
        width: usize,
        luts: &[u64],
        state: &[u8],
        index: usize,
    ) -> Option<usize> {
        let stride = width + 2;
        let mismatch = |p: usize, lut| {
            evaluate(
                lut,
                state[p - stride],
                state[p + 1],
                state[p + stride],
                state[p - 1],
            ) != self.next[p]
        };
        let p = (index / width + 1) * stride + index % width + 1;
        if mismatch(p, luts[index]) {
            return Some(index);
        }
        for (y, row) in luts.chunks_exact(width).enumerate() {
            let start = (y + 1) * stride + 1;
            for (x, &lut) in row.iter().enumerate() {
                if mismatch(start + x, lut) {
                    return Some(y * width + x);
                }
            }
        }
        None
    }

    fn advance(&mut self, width: usize, luts: &[u64], state: &[u8], scan_limit: usize) -> usize {
        // Select the source once per tick. A layout can have few distinct
        // LUTs but millions of distinct horizontal groups.
        if let Some(palette) = &self.palette {
            let (body, tails) = palette.indices.split_at(palette.body_len);
            let output = (self.next.as_mut_slice(), self.active_rows.as_mut_slice());
            match &palette.tables {
                Tables::Affine(groups) => advance_rows(
                    cached_rows(groups, body, tails, width),
                    width,
                    luts,
                    state,
                    output,
                    self.tail_mask,
                    scan_limit,
                ),
                Tables::General(groups) => advance_rows(
                    cached_rows(groups, body, tails, width),
                    width,
                    luts,
                    state,
                    output,
                    self.tail_mask,
                    scan_limit,
                ),
            }
        } else {
            let rows = luts
                .chunks_exact(width)
                .map(|row| (row.as_chunks::<LANES>().0.iter().map(transpose), None));
            advance_rows(
                rows,
                width,
                luts,
                state,
                (&mut self.next, &mut self.active_rows),
                self.tail_mask,
                scan_limit,
            )
        }
    }
}

fn cached_rows<'a, T>(
    groups: &'a [T],
    body: &'a [u16],
    tails: &'a [u16],
    width: usize,
) -> impl Iterator<Item = (impl Iterator<Item = &'a T>, Option<&'a T>)> {
    let group = |&id: &u16| &groups[id as usize];
    body.chunks_exact(width / LANES)
        .enumerate()
        .map(move |(y, ids)| (ids.iter().map(group), tails.get(y).map(group)))
}

// The count is exact up to scan_limit. Above it the scheduler only
// needs to distinguish a full scan from sparse updates.
fn advance_rows<T: Block>(
    rows: impl Iterator<Item = (impl Iterator<Item = T>, Option<T>)>,
    width: usize,
    luts: &[u64],
    state: &[u8],
    (next, active_rows): (&mut [u8], &mut [u8]),
    tail_mask: v128,
    scan_limit: usize,
) -> usize {
    let stride = width + 2;
    let bottom = state.len() - stride;
    next[..stride].copy_from_slice(&state[..stride]);
    next[bottom..].copy_from_slice(&state[bottom..]);
    let mut changed = 0;
    for (y, (tables, tail)) in rows.enumerate() {
        let start = (y + 1) * stride;
        let row = &state[start..start + stride];
        let above = &state[start - stride + 1..start - 1];
        let below = &state[start + stride + 1..start + 2 * stride - 1];
        let dst = &mut next[start..start + stride];
        dst[0] = row[0];
        dst[width + 1] = row[width + 1];
        let (count, outputs) = if changed <= scan_limit {
            advance_row::<true>(tables, above, row, below, dst)
        } else {
            advance_row::<false>(tables, above, row, below, dst)
        };
        changed += count;
        let mut active = v128_any_true(outputs);
        if width % LANES > 1 {
            // A palette can cover all complete groups but run out of room
            // for the right-aligned groups alone.
            // Both writes in the overlap read the same previous tick.
            let x = width - LANES;
            let n = load(&above[x..]);
            let e = load(&row[x + 2..]);
            let s = load(&below[x..]);
            let w = load(&row[x..]);
            let new = match tail {
                Some(cached) => cached.apply(n, e, s, w),
                None => {
                    let fallback =
                        transpose(luts[y * width..(y + 1) * width].last_chunk().unwrap());
                    fallback.apply(n, e, s, w)
                }
            };
            if changed <= scan_limit {
                let diff = v128_xor(new, load(&row[x + 1..]));
                changed += count_edges(v128_and(diff, tail_mask));
            }
            active |= v128_any_true(new);
            store(&mut dst[x + 1..], new);
        } else if width % LANES == 1 {
            let x = width - 1;
            let new = evaluate(luts[y * width + x], above[x], row[x + 2], below[x], row[x]);
            changed += (new ^ row[x + 1]).count_ones() as usize;
            active |= new != 0;
            dst[x + 1] = new;
        }
        active_rows[y] = u8::from(active);
    }
    changed
}
