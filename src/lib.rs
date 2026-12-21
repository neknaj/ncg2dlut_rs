//! Browser adapter for the hand-cpu event engine.
#[allow(dead_code)]
mod grid;
use grid::{Cell, DIRS, E, Grid, N, S, Sim, W, events::Events};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct EventCircuit {
    sim: Events,
    width: u32,
    height: u32,
    ticks: u64,
}

#[wasm_bindgen]
impl EventCircuit {
    /// Row-major LUTs without ghost cells. Initial state is LOW.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, luts: &[u64]) -> Result<EventCircuit, String> {
        if !(1..=4096).contains(&width)
            || !(1..=4096).contains(&height)
            || width * height > 1_048_576
            || luts.len() != (width * height) as usize
        {
            return Err("invalid grid dimensions or LUT count".into());
        }
        let mut g = Grid::new();
        for (i, &lut) in luts.iter().enumerate() {
            if lut == 0 {
                continue;
            }
            let pos = ((i as u32 % width + 1) as i32, (i as u32 / width + 1) as i32);
            let table = std::array::from_fn(|k| ((lut >> (k * 4)) & 15) as u8);
            g.cells.insert(
                pos,
                Cell {
                    table,
                    ..Cell::default()
                },
            );
        }
        let sim = Sim::new(&g, 1, 1, width as usize, height as usize);
        drop(g);
        Ok(Self {
            sim: Events::new(sim),
            width,
            height,
            ticks: 0,
        })
    }

    /// Bit masks: up=1, right=2, down=4, left=8. Index starts at 1.
    #[wasm_bindgen(js_name = setInput)]
    pub fn set_input(&mut self, side: u32, index: u32, high: bool) -> Result<(), String> {
        let d = u8::try_from(side).map_err(|_| "invalid direction")?;
        let (x, y) = match d {
            N => (index, 1),
            E => (self.width, index),
            S => (index, self.height),
            W => (1, index),
            _ => return Err("invalid direction".into()),
        };
        self.check(x, y)?;
        self.sim.set_input((x as i32, y as i32), d, high);
        Ok(())
    }

    #[wasm_bindgen(getter)]
    pub fn tick(&self) -> u64 {
        self.ticks
    }

    #[wasm_bindgen(js_name = stepN)]
    pub fn step_n(&mut self, count: f64) -> Result<(), String> {
        if !(0.0..=u32::MAX as f64).contains(&count) || count.fract() != 0.0 {
            return Err("tick count must be a nonnegative u32".into());
        }
        let count = count as u32;
        for _ in 0..count {
            self.sim.step();
        }
        self.ticks += u64::from(count);
        Ok(())
    }

    #[wasm_bindgen(js_name = getState)]
    pub fn get_state(&self, x: u32, y: u32) -> Result<u8, String> {
        self.check(x, y)?;
        Ok(self.read(x, y))
    }

    /// Read only when a frame is needed. No padding.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut rows = Vec::with_capacity((self.width * self.height) as usize);
        for y in 1..=self.height {
            for x in 1..=self.width {
                rows.push(self.read(x, y));
            }
        }
        rows
    }
}

impl EventCircuit {
    fn check(&self, x: u32, y: u32) -> Result<(), String> {
        if x == 0 || y == 0 || x > self.width || y > self.height {
            return Err("outside grid".into());
        }
        Ok(())
    }
    fn read(&self, x: u32, y: u32) -> u8 {
        DIRS.iter().fold(0, |bits, &d| {
            bits | if self.sim.out((x as i32, y as i32), d) {
                d
            } else {
                0
            }
        })
    }
}
