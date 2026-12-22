//! Event-driven execution for the CPU harness. A copied bit crosses a wire
//! cell in one tick. Delayed toggles preserve that latency even where a LUT
//! computes other outputs. All inputs due at t are applied before evaluating
//! a node once and scheduling changes for t+1.
#[macro_use]
#[path = "kernels.rs"]
mod kernels;

use super::{Sim, opposite, step_of};

pub(crate) struct Events {
    sim: Sim,
    wheel: Wheel,
}
impl Events {
    pub(crate) fn new(sim: Sim) -> Self {
        assert_eq!(sim.tick, 0);
        let wheel = Wheel::compile(&sim);
        Self { sim, wheel }
    }
    pub(crate) fn set_input(&mut self, at: (i32, i32), from: u8, v: bool) {
        let (x, y) = step_of(from);
        let i = self.sim.idx(at.0 + x, at.1 + y);
        let bit = opposite(from);
        if (self.sim.state[i] & bit != 0) != v {
            self.sim.set_input(at, from, v);
            self.wheel.emit(self.wheel.cell[i], bit, self.sim.tick);
        }
    }
    pub(crate) fn out(&self, at: (i32, i32), dir: u8) -> bool {
        self.wheel.bit(
            self.sim.idx(at.0, at.1) * 4 + dir.trailing_zeros() as usize,
            self.sim.tick,
        )
    }
    // The wheel has strictly more slots than the longest wire delay
    // plus one. After a full propagation interval with no emission,
    // every scheduled input has arrived, including on terminal wires.
    pub(crate) fn settled(&self) -> bool {
        self.sim.tick - self.wheel.last_emission >= self.wheel.mask as u64
    }

    pub(crate) fn advance_idle(&mut self, count: u32) {
        debug_assert!(self.settled());
        self.sim.tick += u64::from(count);
    }

    pub(crate) fn step(&mut self) -> usize {
        let work = self.wheel.step(self.sim.tick);
        self.sim.tick += 1;
        work
    }

    /// Recover the simultaneous state, including any pulses partway
    /// along collapsed wires. The simulated ghost cells hold live inputs.
    pub(crate) fn materialize(&self) -> (Box<[u64]>, Vec<u8>) {
        let sim = &self.sim;
        let mut state = sim.state.clone();
        let mut luts = Vec::with_capacity(sim.w * sim.h);
        for y in 1..=sim.h {
            let first = y * sim.stride + 1;
            luts.extend_from_slice(&sim.luts[first..first + sim.w]);
            for (x, value) in state[first..first + sim.w].iter_mut().enumerate() {
                let base = 4 * (first + x);
                *value = (0..4).fold(0, |v, d| {
                    v | (u8::from(self.wheel.bit(base + d, sim.tick)) << d)
                });
            }
        }
        (luts.into_boxed_slice(), state)
    }
}

impl Wheel {
    fn compile(sim: &Sim) -> Self {
        let n = sim.luts.len();
        let src = |i: usize, d: usize| {
            4 * match d {
                0 => i - sim.stride,
                1 => i + 1,
                2 => i + sim.stride,
                _ => i - 1,
            } + (d ^ 2)
        };
        let mut parent: Vec<usize> = (0..4 * n).collect();
        let mut masks = vec![0u8; n];
        let mut deps = vec![0u8; n];

        for &i in &sim.active {
            let i = i as usize;
            let lut = sim.luts[i];
            let f = |a: usize| ((lut >> (a * 4)) & 15) as u8;
            for o in 0..4 {
                if let Some(d) =
                    (0..4).find(|&d| (0..16).all(|a| (f(a) >> o) & 1 == ((a >> d) & 1) as u8))
                {
                    parent[4 * i + o] = src(i, d);
                } else if (0..16).any(|a| f(a) & (1 << o) != 0) {
                    masks[i] |= 1 << o;
                }
            }
            if masks[i] != 0 {
                for d in 0..4 {
                    if (0..16).any(|a| (f(a) ^ f(a ^ (1 << d))) & masks[i] != 0) {
                        deps[i] |= 1 << d;
                    }
                }
            }
        }
        // Follow pure copies to their source. A closed copy cycle stays low.
        let mut roots = vec![(usize::MAX, 0usize); 4 * n];
        let mut seen = vec![usize::MAX; 4 * n];
        let mut path = vec![];
        for k in 0..4 * n {
            let mut j = k;
            while roots[j].0 == usize::MAX {
                if parent[j] == j || seen[j] == k {
                    // A pure copy cycle has no source. The default node
                    // supplies LOW at every tick, including its fanout.
                    roots[j] = (j, 0);
                    break;
                }
                seen[j] = k;
                path.push(j);
                j = parent[j];
            }
            // Memoize each suffix once, including long bus and ring paths.
            let (root, mut d) = roots[j];
            while let Some(i) = path.pop() {
                d += 1;
                roots[i] = if seen[root] == k {
                    (root, 0)
                } else {
                    (root, d)
                };
            }
        }
        let mut sinks = vec![vec![]; 4 * n];
        for i in 0..n {
            for d in 0..4 {
                if deps[i] & (1 << d) != 0 {
                    let (r, delay) = roots[src(i, d)];
                    sinks[r].push((delay, i, 1 << d));
                }
            }
        }
        let size = (roots.iter().map(|&(_, d)| d).max().unwrap() + 2usize).next_power_of_two();
        let luts = &sim.luts;
        let mask = size - 1;
        let mut nodes = vec![Node::default()];
        let mut cell = vec![0; luts.len()];
        let mut work = vec![];
        for (i, &m) in masks.iter().enumerate() {
            if m != 0 {
                cell[i] = nodes.len();
                let lut = luts[i] & (m as u64 * 0x1111111111111111);
                let x = if lut & 15 != 0 {
                    work.push(nodes.len());
                    16
                } else {
                    0
                };
                nodes.push(Node { lut, x, y: 0 });
            }
        }
        // Allow any unused neighbour to be driven by the host.
        for (i, &v) in luts.iter().enumerate() {
            if v == 0 {
                cell[i] = nodes.len();
                nodes.push(Node::default());
            }
        }
        let mut arcs = vec![Arc::default(); 4 * nodes.len()];
        let mut fan = vec![];
        let paths = roots;
        let mut roots = Vec::with_capacity(paths.len());
        for (r, d) in paths {
            let id = cell[r / 4] * 4 + r % 4;
            arcs[id].limit = arcs[id].limit.max(d as u32);
            roots.push((id, d));
        }
        for (i, targets) in sinks.iter().enumerate() {
            if targets.is_empty() {
                continue;
            }
            let a = &mut arcs[cell[i / 4] * 4 + i % 4];
            a.start = fan.len() as u32;
            for &(delay, j, bit) in targets {
                fan.push((delay as u32, ((cell[j] as u32) << 4) | bit as u32));
            }
            a.end = fan.len() as u32;
        }
        Self {
            cell,
            roots,
            nodes,
            mask,
            last_emission: 0,
            slots: vec![Slot::default(); size],
            hist: vec![vec![]; arcs.len()],
            arcs,
            fan,
            work,
        }
    }
    #[inline(always)]
    fn emit(&mut self, i: usize, mut delta: u8, time: u64) {
        self.last_emission = time;
        while delta != 0 {
            let r = 4 * i + delta.trailing_zeros() as usize;
            delta &= delta - 1;
            let a = &mut self.arcs[r];
            a.now = !a.now;
            if a.limit > 0 && a.limit <= 64 {
                let gap = time - a.last;
                let fill = if a.now { 0 } else { u64::MAX };
                a.prior = shift_history!(a.prior, gap, fill);
                a.last = time;
            } else if a.limit != 0 {
                let h = &mut self.hist[r];
                // Remove an even prefix older than every observable sample.
                // Even length preserves the toggle parity at every retained time.
                if h.len() >= 64 && time - h[31] > u64::from(a.limit) {
                    h.drain(..32);
                }
                h.push(time);
            }
            for &(d, v) in &self.fan[a.start as usize..a.end as usize] {
                self.slots[delivery_slot!(time, d as u64, self.mask as u64) as usize].push(v);
            }
        }
    }
    fn bit(&self, i: usize, time: u64) -> bool {
        let (r, d) = self.roots[i];
        if time < d as u64 {
            return false;
        }
        let a = &self.arcs[r];
        if d == 0 {
            return a.now;
        }
        if a.limit <= 64 {
            let at = time - d as u64;
            return if at >= a.last {
                a.now
            } else {
                (a.prior >> (a.last - at - 1)) & 1 != 0
            };
        }
        let h = &self.hist[r];
        h.partition_point(|&x| x <= time - d as u64) % 2 != 0
    }
    fn step(&mut self, t: u64) -> usize {
        // Bit 4 marks a node already queued for this tick.
        let slot = &mut self.slots[t as usize & self.mask];
        for &v in slot.local[..slot.used].iter().chain(slot.extra.iter()) {
            let i = (v >> 4) as usize;
            let x = &mut self.nodes[i].x;
            if *x < 16 {
                self.work.push(i);
            }
            *x = toggle_input!(*x, v as u8);
        }
        slot.used = 0;
        slot.extra.clear();
        let work = self.work.len();
        while let Some(i) = self.work.pop() {
            let n = &mut self.nodes[i];
            n.x &= 15;
            let y = (n.lut >> (4 * n.x)) as u8 & 15;
            let delta = n.y ^ y;
            if delta != 0 {
                n.y = y;
                self.emit(i, delta, t + 1);
            }
        }
        work
    }
}
#[derive(Clone, Default)]
struct Node {
    lut: u64,
    x: u8,
    y: u8,
}
#[derive(Clone, Default)]
struct Arc {
    start: u32,
    end: u32,
    limit: u32,
    now: bool,
    last: u64,
    prior: u64,
}
#[derive(Clone, Default)]
struct Slot {
    used: usize,
    local: [u32; 8],
    extra: Vec<u32>,
}
impl Slot {
    #[inline(always)]
    fn push(&mut self, v: u32) {
        if self.used < 8 {
            self.local[self.used] = v;
            self.used += 1;
        } else {
            self.extra.push(v);
        }
    }
}
#[derive(Clone)]
struct Wheel {
    cell: Vec<usize>,
    roots: Vec<(usize, usize)>,
    nodes: Vec<Node>,
    arcs: Vec<Arc>,
    fan: Vec<(u32, u32)>,
    mask: usize,
    last_emission: u64,
    slots: Vec<Slot>,
    work: Vec<usize>,
    hist: Vec<Vec<u64>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{DIRS, E, Grid, N, S, W};

    #[test]
    fn compare_every_edge_and_tick() {
        // Exercise 64-bit history, the longer timestamp log, simultaneous
        // arrivals, copy cycles, mixed logic/wires and repeated slot reuse.
        for width in [1, 2, 63, 64, 65, 131] {
            let mut g = Grid::new();
            for x in 0..width {
                g.route((x, 0), W, E);
                g.route((x, 0), E, W);
                g.put((x, 0), S, W | E | N, 'x', |i| i.w() ^ i.e() ^ i.n());
                g.put((x, 1), N, N | W, 'n', |i| !(i.n() || i.w()));
                g.route((x, 1), W, E);
                g.route((x, 2), if x == 0 { E } else { W }, E);
                g.route((x, 2), if x + 1 == width { W } else { E }, W);
            }
            let mut reference = Sim::of(&g);
            let mut events = Events::new(Sim::of(&g));
            for t in 0..600 {
                for (point, dir, v) in [
                    ((0, 0), W, t % 2 == 0),
                    ((width - 1, 0), E, t % 5 <= 1),
                    ((0, 1), W, t % 11 < 3),
                ] {
                    reference.set_input(point, dir, v);
                    events.set_input(point, dir, v);
                }
                for x in 0..width {
                    let v = (t + x) % 3 == 1;
                    reference.set_input((x, 0), N, v);
                    events.set_input((x, 0), N, v);
                }
                reference.step();
                events.step();
                for x in 0..width {
                    for y in 0..3 {
                        for dir in DIRS {
                            assert_eq!(
                                events.out((x, y), dir),
                                reference.out((x, y), dir),
                                "width={width} t={t} ({x},{y}) dir={dir}"
                            );
                        }
                    }
                }
            }
        }
    }
}
