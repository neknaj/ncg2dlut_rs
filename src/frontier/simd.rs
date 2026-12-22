//! Evaluate sixteen independent 4-input/4-output LUTs in parallel.
//! Repeated groups share a palette. For high-entropy layouts the same
//! transpose is computed in registers while reading the original LUTs.

use super::{E, N, S, W, evaluate};
use std::arch::wasm32::*;
use std::borrow::Borrow;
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

struct Palette {
    groups: Vec<Group>,
    indices: Vec<u16>,
    body_len: usize,
}

pub(super) struct Plan {
    palette: Option<Palette>,
    tail_mask: v128,
    next: Vec<u8>,
    active_rows: Vec<u8>,
}

// A single busy tick is common on startup, even on a quiet board.
// Construct tables only when the scheduler requests another full scan.
impl Scan {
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
        let changed = plan.advance(width, luts, state, scan_limit);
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

#[inline]
fn count_edges(diff: v128) -> usize {
    (i64x2_extract_lane::<0>(diff).count_ones() + i64x2_extract_lane::<1>(diff).count_ones())
        as usize
}

// Once the scheduler has enough changes to select another dense tick,
// the remaining rows need only compute the new state.
#[inline]
fn advance_row<const COUNT: bool>(
    blocks: impl Iterator<Item = impl Borrow<Group>>,
    above: &[u8],
    row: &[u8],
    below: &[u8],
    dst: &mut [u8],
) -> (usize, v128) {
    let mut changed = 0;
    let mut outputs = i8x16_splat(0);
    for (block, tables) in blocks.enumerate() {
        let x = block * LANES;
        let new = select(
            tables.borrow(),
            load(&above[x..]),
            load(&row[x + 2..]),
            load(&below[x..]),
            load(&row[x..]),
        );
        if COUNT {
            let diff = v128_xor(new, load(&row[x + 1..]));
            changed += count_edges(diff);
        }
        // Only the presence of a HIGH output matters for the overview.
        // Reduce once per row, keeping the accumulator in a vector register.
        outputs = v128_or(outputs, new);
        store(&mut dst[x + 1..], new);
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
        Some(Self {
            groups,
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
            active_rows: vec![0; luts.len() / width],
            tail_mask: load(&mask),
            next,
        })
    }

    fn advance(&mut self, width: usize, luts: &[u64], state: &[u8], scan_limit: usize) -> usize {
        // Select the source once per tick. A layout can have few distinct
        // LUTs but millions of distinct horizontal groups.
        if let Some(palette) = &self.palette {
            let (body, tails) = palette.indices.split_at(palette.body_len);
            let group = |&id: &u16| &palette.groups[id as usize];
            let rows = body
                .chunks_exact(width / LANES)
                .enumerate()
                .map(|(y, ids)| (ids.iter().map(group), tails.get(y).map(group)));
            advance_rows(
                rows,
                width,
                luts,
                state,
                (&mut self.next, &mut self.active_rows),
                self.tail_mask,
                scan_limit,
            )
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

// The count is exact up to scan_limit. Above it the scheduler only
// needs to distinguish a full scan from sparse updates.
fn advance_rows<'a, T: Borrow<Group>>(
    rows: impl Iterator<Item = (impl Iterator<Item = T>, Option<&'a Group>)>,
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
            let fallback;
            let tables = match tail {
                Some(cached) => cached,
                None => {
                    fallback = transpose(luts[y * width..(y + 1) * width].last_chunk().unwrap());
                    &fallback
                }
            };
            // Both writes in the overlap read the same previous tick.
            let x = width - LANES;
            let new = select(
                tables,
                load(&above[x..]),
                load(&row[x + 2..]),
                load(&below[x..]),
                load(&row[x..]),
            );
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
