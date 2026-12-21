//! Bounded-space event scheduling for large boards.
//! Indices in a frontier and in the LUT array exclude the ghost cells.

use crate::{E, N, S, W};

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
        if self.masks[word] == 0 {
            self.words.push(word as u32);
        }
        self.masks[word] |= 1 << (i & 63);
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
}

pub struct Frontier {
    width: usize,
    luts: Box<[u64]>,
    state: Vec<u8>,
    active: Bits,
    next: Bits,
    dirty: Bits,
}

#[inline]
fn padded(i: usize, width: usize) -> usize {
    i + 2 * (i / width) + width + 3
}

impl Frontier {
    pub fn new(width: usize, luts: Box<[u64]>) -> Self {
        let n = luts.len();
        let mut active = Bits::new(n);
        for (i, lut) in luts.iter().enumerate() {
            if lut & 15 != 0 {
                active.insert(i);
            }
        }
        Self {
            width,
            luts,
            state: vec![0; (width + 2) * (n / width + 2)],
            active,
            next: Bits::new(n),
            dirty: Bits::new(n),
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
            self.active.insert((y - 1) * self.width + x - 1);
        }
    }

    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.state[y * (self.width + 2) + x]
    }

    pub fn step(&mut self) {
        let width = self.width;
        let stride = width + 2;
        let n = self.luts.len();
        let s = &mut self.state;
        // The low nibble remains the previous tick for every neighbor.
        for &word in &self.active.words {
            let slot = &mut self.active.masks[word as usize];
            let mut bits = *slot;
            while bits != 0 {
                let i = word as usize * 64 + bits.trailing_zeros() as usize;
                let row = i / width;
                let col = i - row * width;
                let p = i + 2 * row + width + 3;
                let input = ((s[p - stride] & S) >> 2)
                    | ((s[p + 1] & W) >> 2)
                    | ((s[p + stride] & N) << 2)
                    | ((s[p - 1] & E) << 2);
                let new = ((self.luts[i] >> (4 * input)) & 15) as u8;
                let delta = new ^ s[p];
                if delta == 0 {
                    *slot &= !(1u64 << (i & 63));
                } else {
                    s[p] |= new << 4;
                    self.dirty.insert(i);
                    if delta & N != 0 && i >= width {
                        self.next.insert(i - width);
                    }
                    if delta & E != 0 && col + 1 < width {
                        self.next.insert(i + 1);
                    }
                    if delta & S != 0 && i + width < n {
                        self.next.insert(i + width);
                    }
                    if delta & W != 0 && col != 0 {
                        self.next.insert(i - 1);
                    }
                }
                bits &= bits - 1;
            }
        }
        self.active.drain(|i| s[padded(i, width)] >>= 4);
        core::mem::swap(&mut self.active, &mut self.next);
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut cells = Vec::with_capacity(self.luts.len());
        let stride = self.width + 2;
        for row in self.state[stride..self.state.len() - stride].chunks_exact(stride) {
            cells.extend_from_slice(&row[1..stride - 1]);
        }
        cells
    }

    // Return the current output once per changed cell, or request a full frame.
    pub fn changes(&mut self) -> Option<Vec<u32>> {
        let mut updates = Vec::new();
        let limit = (self.luts.len() / 4).min(1 << 20);
        let mut overflow = false;
        self.dirty.drain(|i| {
            if updates.len() == limit {
                overflow = true;
            } else {
                updates.push(((i as u32) << 4) | self.state[padded(i, self.width)] as u32);
            }
        });
        (!overflow).then_some(updates)
    }
}
