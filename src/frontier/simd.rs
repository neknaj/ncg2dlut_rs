//! Evaluate sixteen independent 4-input/4-output LUTs in parallel.
//! The palette is indexed by a horizontal group of sixteen cells.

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

pub(super) struct Plan {
    groups: Vec<Group>,
    indices: Vec<u16>,
    body_len: usize,
    tail_mask: v128,
    next: Vec<u8>,
}

// A single busy tick is common on startup, even on a quiet board.
// Construct tables only when the scheduler requests another full scan.
impl Scan {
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

#[inline]
fn store(bytes: &mut [u8], value: v128) {
    let bytes = &mut bytes[..LANES];
    // SAFETY: the slice owns 16 writable bytes. The store allows byte alignment.
    unsafe { v128_store(bytes.as_mut_ptr().cast(), value) }
}

// Table i holds the output nibbles for input 2i and 2i+1 in each lane.
fn transpose(tables: &[u64; LANES]) -> Group {
    std::array::from_fn(|i| load(&tables.map(|lut| (lut >> (8 * i)) as u8)))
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
    groups: &[Group],
    ids: &[u16],
    above: &[u8],
    row: &[u8],
    below: &[u8],
    dst: &mut [u8],
) -> usize {
    let mut changed = 0;
    for (block, &id) in ids.iter().enumerate() {
        let x = block * LANES;
        let new = select(
            &groups[id as usize],
            load(&above[x..]),
            load(&row[x + 2..]),
            load(&below[x..]),
            load(&row[x..]),
        );
        if COUNT {
            let diff = v128_xor(new, load(&row[x + 1..]));
            changed += count_edges(diff);
        }
        store(&mut dst[x + 1..], new);
    }
    changed
}

impl Plan {
    fn compile(width: usize, luts: &[u64], len: usize) -> Option<Self> {
        if width < LANES {
            return None;
        }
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
        let mut next = Vec::new();
        next.try_reserve_exact(len).ok()?;
        next.resize(len, 0);
        // The final vector ends at the right edge of the row. Only its
        // previously unprocessed suffix contributes to the change count.
        let mut mask = [u8::MAX; LANES];
        mask[..LANES - width % LANES].fill(0);
        Some(Self {
            groups,
            indices,
            body_len,
            tail_mask: load(&mask),
            next,
        })
    }

    // The count is exact up to scan_limit. Above it the scheduler only
    // needs to distinguish a full scan from sparse updates.
    fn advance(&mut self, width: usize, luts: &[u64], state: &[u8], scan_limit: usize) -> usize {
        let stride = width + 2;
        let bottom = state.len() - stride;
        self.next[..stride].copy_from_slice(&state[..stride]);
        self.next[bottom..].copy_from_slice(&state[bottom..]);
        let mut changed = 0;
        let (body, tails) = self.indices.split_at(self.body_len);
        for (y, ids) in body.chunks_exact(width / LANES).enumerate() {
            let start = (y + 1) * stride;
            let row = &state[start..start + stride];
            let above = &state[start - stride + 1..start - 1];
            let below = &state[start + stride + 1..start + 2 * stride - 1];
            let dst = &mut self.next[start..start + stride];
            dst[0] = row[0];
            dst[width + 1] = row[width + 1];
            if changed <= scan_limit {
                changed += advance_row::<true>(&self.groups, ids, above, row, below, dst);
            } else {
                advance_row::<false>(&self.groups, ids, above, row, below, dst);
            }
            if let Some(&id) = tails.get(y) {
                // Both writes in the overlap read the same previous tick.
                let x = width - LANES;
                let new = select(
                    &self.groups[id as usize],
                    load(&above[x..]),
                    load(&row[x + 2..]),
                    load(&below[x..]),
                    load(&row[x..]),
                );
                if changed <= scan_limit {
                    let diff = v128_xor(new, load(&row[x + 1..]));
                    changed += count_edges(v128_and(diff, self.tail_mask));
                }
                store(&mut dst[x + 1..], new);
            } else {
                for x in ids.len() * LANES..width {
                    let new = evaluate(luts[y * width + x], above[x], row[x + 2], below[x], row[x]);
                    changed += (new ^ row[x + 1]).count_ones() as usize;
                    dst[x + 1] = new;
                }
            }
        }
        changed
    }
}
