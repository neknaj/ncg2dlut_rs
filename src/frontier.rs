//! Bounded-space event scheduling for large boards.
//! Bitsets and sparse LUT pages index the padded state. Flat LUTs and
//! returned indices omit ghost cells.

use crate::{E, N, S, W};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd;

const LOW_NIBBLES: u64 = u64::from_le_bytes([15; 8]);

struct Bits {
    masks: Vec<u64>,
    words: Vec<u32>,
}

impl Bits {
    fn new(n: usize) -> Self {
        Self {
            masks: vec![0; n.div_ceil(64)],
            words: Vec::new(),
        }
    }
    #[inline]
    fn insert(&mut self, i: usize) {
        let word = i >> 6;
        let slot = &mut self.masks[word];
        if *slot == 0 {
            self.words.push(word as u32);
        }
        *slot |= 1 << (i & 63);
    }

    fn drain(&mut self, mut visit: impl FnMut(usize)) {
        for w in self.words.drain(..) {
            let mut bits = core::mem::take(&mut self.masks[w as usize]);
            while bits != 0 {
                visit(w as usize * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }

    #[inline]
    fn exceeds(&self, limit: usize) -> bool {
        // Each listed word contributes at most 64 cells. Avoid counting
        // individual bits on small frontiers.
        if self.words.len() * 64 <= limit {
            return false;
        }
        let mut count = 0;
        for &word in &self.words {
            count += self.masks[word as usize].count_ones() as usize;
            if count > limit {
                return true;
            }
        }
        false
    }

    fn clear(&mut self) {
        for word in self.words.drain(..) {
            self.masks[word as usize] = 0;
        }
    }

    #[inline]
    fn neighbors(&mut self, p: usize, x: usize, delta: u8, stride: usize, len: usize) {
        if delta & N != 0 && p >= 2 * stride {
            self.insert(p - stride);
        }
        if delta & E != 0 && x + 2 < stride {
            self.insert(p + 1);
        }
        if delta & S != 0 && p + 2 * stride < len {
            self.insert(p + stride);
        }
        if delta & W != 0 && x > 1 {
            self.insert(p - 1);
        }
    }
}

pub struct Frontier {
    width: usize,
    area: usize,
    // Flat LUTs are row-major without padding. A sparse table stores
    // one block per populated 64-bit word of the padded frontier.
    luts: Box<[u64]>,
    offsets: Box<[u32]>,
    state: Vec<u8>,
    // Swap only two pointers at the end of a sparse tick.
    active: Box<Bits>,
    next: Box<Bits>,
    dirty: Bits,
    scan_limit: usize,
    dense: bool,
    full_dirty: bool,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    scan: simd::Scan,
}

// Convert a padded index to the LUT index and 1-based column.
#[inline]
fn unpadded(p: usize, width: usize) -> (usize, usize) {
    let stride = width + 2;
    let row = p / stride;
    let col = p - row * stride;
    ((row - 1) * width + col - 1, col)
}

#[inline]
fn eight(s: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(s[i..i + 8].try_into().unwrap())
}

#[inline]
fn evaluate(lut: u64, above: u8, right: u8, below: u8, left: u8) -> u8 {
    // The input mask times four is the bit offset of the output nibble.
    let shift = (above & S) | (right & W) | (((below & N) | (left & E)) << 4);
    (lut >> shift) as u8 & 15
}

impl Frontier {
    // Estimate activity over the first two steps with LOW external inputs.
    // A board of constants changes only once. Avoid compiling a large event
    // graph for oscillators which already require whole-board scans.
    pub fn starts_dense(width: usize, luts: &[u64]) -> bool {
        let n = luts.len();
        let threshold = n / 5;
        if n < 16
            || luts
                .iter()
                .filter(|&&lut| lut & 15 != 0)
                .nth(threshold)
                .is_none()
        {
            return false;
        }
        let mut changed = 0;
        for (i, &lut) in luts.iter().enumerate() {
            let x = i % width;
            let above = if i >= width { luts[i - width] as u8 } else { 0 };
            let right = if x + 1 < width { luts[i + 1] as u8 } else { 0 };
            let below = if i + width < n {
                luts[i + width] as u8
            } else {
                0
            };
            let left = if x != 0 { luts[i - 1] as u8 } else { 0 };
            if evaluate(lut, above, right, below, left) != lut as u8 & 15 {
                changed += 1;
                if changed > threshold {
                    return true;
                }
            }
        }
        false
    }

    pub fn resume(width: usize, luts: Box<[u64]>, state: Vec<u8>) -> Self {
        let mut sim = Self::new(width, luts);
        sim.state = state;
        // The next update reads all neighbors, including in-flight inputs.
        // A delta consumer may still hold an older wire-engine snapshot.
        sim.dense = true;
        sim.full_dirty = true;
        sim
    }

    pub fn new(width: usize, luts: Box<[u64]>) -> Self {
        let n = luts.len();
        let stride = width + 2;
        let len = stride * (n / width + 2);
        // Above roughly a fifth of the board a sequential scan becomes
        // cheaper than scheduling individual cells in large Wasm workloads.
        let scan_limit = n / 5;
        let mut active = Bits::new(len);
        let mut initial = 0;
        'rows: for (y, row) in luts.chunks_exact(width).enumerate() {
            for (x, lut) in row.iter().enumerate() {
                if lut & 15 != 0 {
                    initial += 1;
                    if initial > scan_limit {
                        break 'rows;
                    }
                    active.insert((y + 1) * stride + x + 1);
                }
            }
        }
        Self::build(width, n, luts, Box::default(), active, initial > scan_limit)
    }

    pub fn from_sparse(width: usize, height: usize, entries: &[[u32; 3]]) -> Result<Self, String> {
        let area = width * height;
        let stride = width + 2;
        let len = stride * (height + 2);
        let mut offsets = vec![0u32; len.div_ceil(64)];
        let mut luts = vec![0; 64]; // Offset zero denotes an empty word.
        let mut active = Bits::new(len);
        for &[i, lo, hi] in entries {
            let i = i as usize;
            let lut = (u64::from(hi) << 32) | u64::from(lo);
            if i >= area || lut == 0 {
                return Err("invalid sparse LUT entry".into());
            }
            let p = (1 + i / width) * stride + 1 + i % width;
            let offset = &mut offsets[p >> 6];
            if *offset == 0 {
                *offset = luts.len() as u32;
                luts.resize(luts.len() + 64, 0);
            }
            let entry = &mut luts[*offset as usize + (p & 63)];
            if *entry != 0 {
                return Err("duplicate sparse LUT entry".into());
            }
            *entry = lut;
            if lut & 15 != 0 {
                active.insert(p);
            }
        }
        Ok(Self::build(
            width,
            area,
            luts.into_boxed_slice(),
            offsets.into_boxed_slice(),
            active,
            false,
        ))
    }

    fn build(
        width: usize,
        area: usize,
        luts: Box<[u64]>,
        offsets: Box<[u32]>,
        active: Bits,
        dense: bool,
    ) -> Self {
        let len = (width + 2) * (area / width + 2);
        Self {
            width,
            area,
            luts,
            offsets,
            state: vec![0; len],
            active: Box::new(active),
            next: Box::new(Bits::new(len)),
            dirty: Bits::new(len),
            scan_limit: area / 5,
            dense,
            full_dirty: false,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            scan: simd::Scan::default(),
        }
    }

    pub fn set_input(&mut self, x: usize, y: usize, side: u8, high: bool) {
        let stride = self.width + 2;
        let p = y * stride + x;
        let (ghost, out) = match side {
            N => (p - stride, S),
            E => (p + 1, W),
            S => (p + stride, N),
            W => (p - 1, E),
            _ => unreachable!(),
        };
        let value = if high { out } else { 0 };
        if self.state[ghost] != value {
            self.state[ghost] = value;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            self.scan.input_changed();
            if !self.dense {
                self.active.insert(p);
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub fn repeats_after_two(&self) -> bool {
        self.dense && self.scan.repeats_after_two()
    }

    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.state[y * (self.width + 2) + x]
    }

    pub fn settled(&self) -> bool {
        !self.dense && self.active.words.is_empty()
    }

    #[inline(always)]
    pub fn step(&mut self) {
        let width = self.width;
        let stride = width + 2;
        if self.offsets.is_empty() && (self.dense || self.active.exceeds(self.scan_limit)) {
            self.active.clear();
            self.step_dense();
            return;
        }
        if self.active.words.is_empty() {
            return;
        }
        let s = &mut self.state;
        // The low nibble remains the previous tick for every neighbor.
        for &word in &self.active.words {
            let slot = &mut self.active.masks[word as usize];
            // An unallocated word only contains empty cells. These stay
            // LOW even if an adjacent output or boundary input changes.
            let page = if self.offsets.is_empty() {
                None
            } else {
                let offset = self.offsets[word as usize] as usize;
                if offset == 0 {
                    *slot = 0;
                    continue;
                }
                Some(&self.luts[offset..offset + 64])
            };
            let mut bits = *slot;
            while bits != 0 {
                let p = word as usize * 64 + bits.trailing_zeros() as usize;
                let (lut, col) = if let Some(block) = page {
                    (block[p & 63], p % stride)
                } else {
                    let (i, col) = unpadded(p, width);
                    (self.luts[i], col)
                };
                let new = evaluate(lut, s[p - stride], s[p + 1], s[p + stride], s[p - 1]);
                let delta = new ^ s[p];
                if delta == 0 {
                    *slot &= !(1u64 << (p & 63));
                } else {
                    s[p] |= new << 4;
                    self.dirty.insert(p);
                    self.next.neighbors(p, col, delta, stride, s.len());
                }
                bits &= bits - 1;
            }
        }
        self.active.drain(|p| s[p] >>= 4);
        core::mem::swap(&mut self.active, &mut self.next);
    }

    #[inline(never)]
    fn step_dense(&mut self) {
        let width = self.width;
        let stride = width + 2;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some((changed, old)) =
            self.scan
                .step(width, &self.luts, &mut self.state, self.scan_limit)
        {
            self.dense = changed > self.scan_limit;
            self.full_dirty |= self.dense;
            if !self.dense && changed != 0 {
                // Both ghost layers are identical. A changed index is
                // always an interior cell in the padded coordinate space.
                for (p, (&a, &b)) in old.iter().zip(&self.state).enumerate() {
                    let delta = a ^ b;
                    if delta != 0 {
                        self.dirty.insert(p);
                        self.active
                            .neighbors(p, p % stride, delta, stride, old.len());
                    }
                }
            }
            return;
        }
        let mut changed_edges = 0;
        // Stage in the high nibble. Every read still uses the low nibble,
        // including reads of the previous row and the preceding block.
        for (y, luts) in self.luts.chunks_exact(width).enumerate() {
            let (head, rest) = self.state.split_at_mut((y + 1) * stride);
            let above = &head[y * stride + 1..(y + 1) * stride - 1];
            let (row, below) = rest.split_at_mut(stride);
            let below = &below[1..stride - 1];
            let (blocks, tail) = luts.as_chunks::<8>();
            for (block, tables) in blocks.iter().enumerate() {
                let x = block * 8;
                // Compute eight independent LUT offsets, one in each byte.
                let shifts = (eight(above, x) & u64::from_le_bytes([S; 8]))
                    | (eight(row, x + 2) & u64::from_le_bytes([W; 8]))
                    | ((eight(below, x) & u64::from_le_bytes([N; 8])) << 4)
                    | ((eight(row, x) & u64::from_le_bytes([E; 8])) << 4);
                let values =
                    std::array::from_fn(|k| (tables[k] >> ((shifts >> (k * 8)) & 0x3c)) as u8 & 15);
                let new = u64::from_le_bytes(values);
                let old = eight(row, x + 1);
                changed_edges += (new ^ old).count_ones() as usize;
                row[x + 1..x + 9].copy_from_slice(&(old | new << 4).to_le_bytes());
            }
            for x in width - tail.len()..width {
                let new = evaluate(luts[x], above[x], row[x + 2], below[x], row[x]);
                changed_edges += (new ^ row[x + 1]).count_ones() as usize;
                row[x + 1] |= new << 4;
            }
        }
        // Each changed output bit can activate at most one neighbor.
        // Rebuild the exact frontier when this upper bound is small.
        self.dense = changed_edges > self.scan_limit;
        let len = self.state.len();
        let rows = self.state[stride..len - stride].chunks_exact_mut(stride);
        if self.dense || changed_edges == 0 {
            // A pending full refresh survives until changes() consumes it.
            self.full_dirty |= self.dense;
            for row in rows {
                let (words, tail) = row[1..stride - 1].as_chunks_mut::<8>();
                for word in words {
                    *word = ((u64::from_ne_bytes(*word) >> 4) & LOW_NIBBLES).to_ne_bytes();
                }
                for value in tail {
                    *value >>= 4;
                }
            }
        } else {
            for (y, row) in rows.enumerate() {
                for (x, value) in row[1..stride - 1].iter_mut().enumerate() {
                    let old = *value & 15;
                    *value >>= 4;
                    let delta = old ^ *value;
                    if delta != 0 {
                        let p = (y + 1) * stride + x + 1;
                        self.dirty.insert(p);
                        self.active.neighbors(p, x + 1, delta, stride, len);
                    }
                }
            }
        }
    }

    pub fn padded_state(&self) -> &[u8] {
        &self.state
    }

    pub fn active_rows(&self) -> Vec<u8> {
        // A dense SIMD step already saw every interior cell. After sparse
        // updates those flags could be stale, so inspect the current state.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if self.dense
            && let Some(flags) = self.scan.active_rows()
        {
            return flags.to_vec();
        }
        let stride = self.width + 2;
        self.state[stride..self.state.len() - stride]
            .chunks_exact(stride)
            .map(|padded| {
                let row = &padded[1..stride - 1];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                let on = simd::row_active(row);
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                let on = row.iter().any(|&v| v != 0);
                u8::from(on)
            })
            .collect()
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut cells = Vec::with_capacity(self.area);
        let stride = self.width + 2;
        for row in self.state[stride..self.state.len() - stride].chunks_exact(stride) {
            cells.extend_from_slice(&row[1..stride - 1]);
        }
        cells
    }

    // Return the current output once per changed cell, or request a full frame.
    pub fn changes(&mut self) -> Option<Vec<u32>> {
        let mut updates = Vec::new();
        let limit = (self.area / 4).min(1 << 20);
        if core::mem::take(&mut self.full_dirty) || self.dirty.exceeds(limit) {
            self.dirty.clear();
            return None;
        }
        self.dirty.drain(|p| {
            let (i, _) = unpadded(p, self.width);
            updates.push(((i as u32) << 4) | self.state[p] as u32);
        });
        Some(updates)
    }
}
