//! Hand placement on the NCG2D LUT grid and a cycle simulator.
//!
//! A cell reads one bit from each neighbour (the neighbour's output toward
//! it) and drives one bit toward each neighbour on the next tick. Directions
//! are the bits N = 1 (y - 1), E = 2 (x + 1), S = 4 (y + 1), W = 8 (x - 1).

pub(crate) mod events;
use std::collections::HashMap;

pub const N: u8 = 1;
pub const E: u8 = 2;
pub const S: u8 = 4;
pub const W: u8 = 8;
pub const DIRS: [u8; 4] = [N, E, S, W];

pub fn opposite(d: u8) -> u8 {
    match d {
        N => S,
        S => N,
        E => W,
        W => E,
        _ => panic!("not a direction: {d}"),
    }
}

pub fn step_of(d: u8) -> (i32, i32) {
    match d {
        N => (0, -1),
        S => (0, 1),
        E => (1, 0),
        W => (-1, 0),
        _ => panic!("not a direction: {d}"),
    }
}

/// Direction from a to the adjacent cell b.
pub fn toward(a: (i32, i32), b: (i32, i32)) -> u8 {
    match (b.0 - a.0, b.1 - a.1) {
        (0, -1) => N,
        (0, 1) => S,
        (1, 0) => E,
        (-1, 0) => W,
        d => panic!("cells {a:?} and {b:?} are not adjacent ({d:?})"),
    }
}

/// Inputs of a cell for one evaluation.
#[derive(Clone, Copy)]
pub struct In(pub u8);
impl In {
    pub fn n(self) -> bool {
        self.0 & N != 0
    }
    pub fn e(self) -> bool {
        self.0 & E != 0
    }
    pub fn s(self) -> bool {
        self.0 & S != 0
    }
    pub fn w(self) -> bool {
        self.0 & W != 0
    }
    pub fn get(self, d: u8) -> bool {
        self.0 & d != 0
    }
}

#[derive(Clone, Default)]
pub struct Cell {
    /// Output nibble for each input nibble.
    pub table: [u8; 16],
    pub outs: u8,
    pub ins: u8,
    pub tag: char,
}

impl Cell {
    pub fn lut(&self) -> u64 {
        (0..16).fold(0, |a, i| a | (u64::from(self.table[i] & 15) << (4 * i)))
    }
}

#[derive(Clone, Default)]
pub struct Grid {
    pub cells: HashMap<(i32, i32), Cell>,
}

impl Grid {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drive output `out` of cell (x, y) with `f` of the inputs in `ins`.
    pub fn put(&mut self, at: (i32, i32), out: u8, ins: u8, tag: char, f: impl Fn(In) -> bool) {
        let c = self.cells.entry(at).or_default();
        assert!(
            c.outs & out == 0,
            "cell {at:?} output {out} already driven (tag {})",
            c.tag
        );
        c.outs |= out;
        c.ins |= ins;
        if c.tag == '\0' || c.tag == '.' || c.tag == '+' {
            c.tag = tag;
        }
        for i in 0..16u8 {
            // The function may only depend on the declared inputs.
            let masked = i & ins;
            if f(In(masked)) {
                c.table[i as usize] |= out;
            }
        }
    }

    pub fn used(&self, at: (i32, i32)) -> bool {
        self.cells.contains_key(&at)
    }

    pub fn outs(&self, at: (i32, i32)) -> u8 {
        self.cells.get(&at).map_or(0, |c| c.outs)
    }

    /// Pass the input from `from` to the output `to`.
    pub fn route(&mut self, at: (i32, i32), from: u8, to: u8) {
        let tag = match (from | to, from & (N | S) != 0 && to & (N | S) != 0) {
            (_, true) => '|',
            (x, _) if x == E | W => '-',
            _ => '+',
        };
        self.put(at, to, from, tag, move |i| i.get(from));
    }

    /// Lay a wire through `cells` (each adjacent to the next). The signal enters
    /// the first cell from direction `from` and leaves the last toward `to`.
    /// Returns the delay in ticks from the first cell's input to the last
    /// cell's output (one per cell).
    pub fn wire(&mut self, cells: &[(i32, i32)], from: u8, to: u8) -> u32 {
        for (k, &c) in cells.iter().enumerate() {
            let fin = if k == 0 {
                from
            } else {
                toward(c, cells[k - 1])
            };
            let fout = if k + 1 == cells.len() {
                to
            } else {
                toward(c, cells[k + 1])
            };
            self.route(c, fin, fout);
        }
        cells.len() as u32
    }

    /// Straight or L-shaped list of cells from a to b (inclusive), moving in x
    /// first when `x_first`.
    pub fn line(a: (i32, i32), b: (i32, i32), x_first: bool) -> Vec<(i32, i32)> {
        let mut v = vec![a];
        let mut p = a;
        let go = |p: &mut (i32, i32), v: &mut Vec<(i32, i32)>, axis: usize| {
            let target = if axis == 0 { b.0 } else { b.1 };
            loop {
                let cur = if axis == 0 { p.0 } else { p.1 };
                if cur == target {
                    break;
                }
                let d = (target - cur).signum();
                if axis == 0 {
                    p.0 += d
                } else {
                    p.1 += d
                }
                v.push(*p);
            }
        };
        if x_first {
            go(&mut p, &mut v, 0);
            go(&mut p, &mut v, 1);
        } else {
            go(&mut p, &mut v, 1);
            go(&mut p, &mut v, 0);
        }
        v
    }

    pub fn bounds(&self) -> (i32, i32, i32, i32) {
        let mut b = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for &(x, y) in self.cells.keys() {
            b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
        }
        b
    }

    pub fn ascii(&self) -> String {
        let (x0, y0, x1, y1) = self.bounds();
        let mut s = String::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                s.push(self.cells.get(&(x, y)).map_or(' ', |c| c.tag));
            }
            s.push('\n');
        }
        s
    }
}

/// Synchronous simulation of a grid with a one-cell border of host-driven
/// virtual cells.
pub struct Sim {
    pub x0: i32,
    pub y0: i32,
    pub w: usize,
    pub h: usize,
    stride: usize,
    luts: Vec<u64>,
    active: Vec<u32>,
    pub state: Vec<u8>,
    next: Vec<u8>,
    pub tick: u64,
}

impl Sim {
    /// Simulate the region (x0, y0) .. (x0 + w, y0 + h).
    pub fn new(g: &Grid, x0: i32, y0: i32, w: usize, h: usize) -> Self {
        let stride = w + 2;
        let mut luts = vec![0u64; stride * (h + 2)];
        for (&(x, y), c) in &g.cells {
            let (cx, cy) = (x - x0, y - y0);
            assert!(
                cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h,
                "cell {x},{y} outside"
            );
            luts[(cy as usize + 1) * stride + cx as usize + 1] = c.lut();
        }
        let active = (0..luts.len())
            .filter(|&i| luts[i] != 0)
            .map(|i| i as u32)
            .collect();
        let n = luts.len();
        Self {
            x0,
            y0,
            w,
            h,
            stride,
            luts,
            active,
            state: vec![0; n],
            next: vec![0; n],
            tick: 0,
        }
    }

    pub fn of(g: &Grid) -> Self {
        let (x0, y0, x1, y1) = g.bounds();
        Self::new(g, x0, y0, (x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize)
    }

    fn idx(&self, x: i32, y: i32) -> usize {
        let (cx, cy) = (x - self.x0 + 1, y - self.y0 + 1);
        assert!(cx >= 0 && cy >= 0 && (cx as usize) < self.w + 2 && (cy as usize) < self.h + 2);
        cy as usize * self.stride + cx as usize
    }

    /// Drive the input of cell `at` arriving from direction `from` (the
    /// neighbour there must be outside the simulated region).
    pub fn set_input(&mut self, at: (i32, i32), from: u8, v: bool) {
        let (dx, dy) = step_of(from);
        let i = self.idx(at.0 + dx, at.1 + dy);
        assert_eq!(self.luts[i], 0, "input neighbour of {at:?} is a cell");
        let bit = opposite(from);
        if v {
            self.state[i] |= bit;
        } else {
            self.state[i] &= !bit;
        }
    }

    /// Output of cell `at` toward `dir` as of the current tick.
    pub fn out(&self, at: (i32, i32), dir: u8) -> bool {
        self.state[self.idx(at.0, at.1)] & dir != 0
    }

    pub fn step(&mut self) {
        let st = self.stride;
        let s = &self.state;
        for &i in &self.active {
            let i = i as usize;
            let inp = ((s[i - st] >> 2) & 1)
                | (((s[i + 1] >> 3) & 1) << 1)
                | ((s[i + st] & 1) << 2)
                | (((s[i - 1] >> 1) & 1) << 3);
            self.next[i] = ((self.luts[i] >> (4 * inp)) & 15) as u8;
        }
        for &i in &self.active {
            let i = i as usize;
            self.state[i] = self.next[i];
        }
        self.tick += 1;
    }

    pub fn run(&mut self, n: u64) {
        for _ in 0..n {
            self.step();
        }
    }
}

impl Grid {
    fn in_free(&self, at: (i32, i32), d: u8) -> bool {
        self.cells.get(&at).is_none_or(|c| c.ins & d == 0)
    }
    fn out_free(&self, at: (i32, i32), d: u8) -> bool {
        self.cells.get(&at).is_none_or(|c| c.outs & d == 0)
    }

    /// Shortest free path for a signal leaving `from` toward `dir` and
    /// entering `to` from `to_from`. Cells for which `ok` is false are not
    /// used. Returns the wire cells (excluding both ends).
    pub fn find_path(
        &self,
        from: (i32, i32),
        dir: u8,
        to: (i32, i32),
        to_from: u8,
        ok: &dyn Fn((i32, i32)) -> bool,
        limit: usize,
    ) -> Option<Vec<(i32, i32)>> {
        use std::collections::VecDeque;
        if !self.out_free(from, dir) || !self.in_free(to, to_from) {
            return None;
        }
        let (dx, dy) = step_of(dir);
        let first = (from.0 + dx, from.1 + dy);
        let (tx, ty) = step_of(to_from);
        let last = (to.0 + tx, to.1 + ty);
        let mut prev: HashMap<((i32, i32), u8), ((i32, i32), u8)> = HashMap::new();
        let mut q = VecDeque::new();
        let start = (first, opposite(dir));
        if !ok(first) || !self.in_free(first, opposite(dir)) {
            return None;
        }
        q.push_back((start, 0usize));
        prev.insert(start, start);
        while let Some(((c, i), dist)) = q.pop_front() {
            if c == last && self.out_free(c, opposite(to_from)) {
                let mut path = vec![c];
                let mut s = (c, i);
                while s != start {
                    s = prev[&s];
                    path.push(s.0);
                }
                path.reverse();
                return Some(path);
            }
            if dist >= limit {
                continue;
            }
            for o in DIRS {
                if o == i || !self.out_free(c, o) {
                    continue;
                }
                let (ox, oy) = step_of(o);
                let n = (c.0 + ox, c.1 + oy);
                let ni = opposite(o);
                if !ok(n) || !self.in_free(n, ni) || prev.contains_key(&(n, ni)) {
                    continue;
                }
                prev.insert((n, ni), (c, i));
                q.push_back(((n, ni), dist + 1));
            }
        }
        None
    }

    /// Route a static net and lay it; returns its delay in ticks counted from
    /// the source cell's output to the sink cell's input (wire cells + 1).
    pub fn connect(
        &mut self,
        from: (i32, i32),
        dir: u8,
        to: (i32, i32),
        to_from: u8,
        ok: &dyn Fn((i32, i32)) -> bool,
    ) -> u32 {
        let path = self
            .find_path(from, dir, to, to_from, ok, 4000)
            .unwrap_or_else(|| {
                panic!("no route from {from:?} toward {dir} to {to:?} from {to_from}")
            });
        self.wire(&path, opposite(dir), opposite(to_from));
        path.len() as u32 + 1
    }
}
