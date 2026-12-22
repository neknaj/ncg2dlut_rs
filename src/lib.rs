//! Browser adapter for the hand-cpu event engine.
mod frontier;
#[allow(dead_code)]
mod grid;
use frontier::Frontier;
use grid::{Cell, DIRS, E, Grid, N, S, Sim, W, events::Events};
use wasm_bindgen::prelude::*;

enum Engine {
    Wires(Box<Events>),
    Cells(Frontier),
}

#[wasm_bindgen]
pub struct EventCircuit {
    sim: Engine,
    width: u32,
    height: u32,
    ticks: u64,
    busy: u8,
}

fn grid_area(width: u32, height: u32) -> Option<usize> {
    if (1..=8192).contains(&width) && (1..=8192).contains(&height) {
        Some((width * height) as usize)
    } else {
        None
    }
}

/// Incrementally prepare a flat circuit without retaining a second board
/// of LUTs in the JavaScript heap. The caller supplies complete rows or
/// any other consecutive groups of cells in row-major order.
#[wasm_bindgen]
pub struct LutInput {
    width: u32,
    height: u32,
    luts: Vec<u64>,
}

#[wasm_bindgen]
impl LutInput {
    pub fn append(&mut self, luts: &[u64]) -> Result<(), String> {
        let count = (self.width * self.height) as usize;
        if luts.len() > count - self.luts.len() {
            return Err("too many LUTs".into());
        }
        self.luts.extend_from_slice(luts);
        Ok(())
    }

    pub fn finish(self) -> Result<EventCircuit, String> {
        EventCircuit::new(self.width, self.height, self.luts.into_boxed_slice())
    }
}

#[wasm_bindgen]
impl EventCircuit {
    /// Row-major LUTs without ghost cells. Initial state is LOW.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, luts: Box<[u64]>) -> Result<EventCircuit, String> {
        if grid_area(width, height) != Some(luts.len()) {
            return Err("invalid grid dimensions or LUT count".into());
        }
        if luts.len() > 65_536 || Frontier::starts_dense(width as usize, &luts) {
            return Ok(Self {
                sim: Engine::Cells(Frontier::new(width as usize, luts)),
                width,
                height,
                ticks: 0,
                busy: 0,
            });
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
            sim: Engine::Wires(Box::new(Events::new(sim))),
            width,
            height,
            ticks: 0,
            busy: 0,
        })
    }

    /// Receive a flat table in bounded chunks. Finish consumes the input.
    #[wasm_bindgen(js_name = beginLuts)]
    pub fn begin_luts(width: u32, height: u32) -> Result<LutInput, String> {
        let count = grid_area(width, height).ok_or("invalid grid dimensions")?;
        Ok(LutInput {
            width,
            height,
            luts: Vec::with_capacity(count),
        })
    }

    /// Nonempty LUTs in (zero-based index, low word, high word) order.
    /// All other cells and the initial state are LOW.
    #[wasm_bindgen(js_name = fromSparse)]
    pub fn from_sparse(width: u32, height: u32, entries: &[u32]) -> Result<EventCircuit, String> {
        let (cells, tail) = entries.as_chunks::<3>();
        let count = grid_area(width, height).ok_or("invalid grid dimensions")?;
        if !tail.is_empty() || cells.len() > count {
            return Err("invalid sparse LUT count".into());
        }
        Ok(Self {
            sim: Engine::Cells(Frontier::from_sparse(
                width as usize,
                height as usize,
                cells,
            )?),
            width,
            height,
            ticks: 0,
            busy: 0,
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
        match &mut self.sim {
            Engine::Wires(sim) => sim.set_input((x as i32, y as i32), d, high),
            Engine::Cells(sim) => sim.set_input(x as usize, y as usize, d, high),
        }
        Ok(())
    }

    #[wasm_bindgen(getter)]
    pub fn tick(&self) -> u64 {
        self.ticks
    }

    #[wasm_bindgen(js_name = stepN)]
    pub fn step_n(&mut self, count: f64) -> Result<(), String> {
        let count = ticks(count)?;
        self.advance(count, |_| {});
        Ok(())
    }

    /// Step with held boundary inputs. Return the four output bits of each
    /// requested cell after each tick, in tick-major order. The complete
    /// request is checked before the first step.
    #[wasm_bindgen(js_name = stepSamples)]
    pub fn step_samples(&mut self, count: f64, points: &[u16]) -> Result<Vec<u8>, String> {
        let count = ticks(count)?;
        let sites = self.sites(points)?;
        if count > 65_535 || sites.len() > 65_536 / (count as usize).max(1) {
            return Err("at most 65535 ticks and 65536 samples per batch".into());
        }
        let total = count as usize * sites.len();
        let mut samples = Vec::with_capacity(total);
        self.advance(count, |sim| {
            for &[x, y] in sites {
                samples.push(sim.read(u32::from(x), u32::from(y)));
            }
        });
        // A fixed point contributes one row, a verified cycle two.
        // Copy complete repetitions plus a possible partial final pair.
        while samples.len() < total {
            let n = samples.len().min(total - samples.len());
            samples.extend_from_within(..n);
        }
        Ok(samples)
    }

    #[wasm_bindgen(js_name = getState)]
    pub fn get_state(&self, x: u32, y: u32) -> Result<u8, String> {
        self.check(x, y)?;
        Ok(self.read(x, y))
    }

    /// Read 1-based (x, y) pairs in order, without consuming pending changes.
    #[wasm_bindgen(js_name = getStates)]
    pub fn get_states(&self, points: &[u16]) -> Result<Vec<u8>, String> {
        let sites = self.sites(points)?;
        Ok(sites
            .iter()
            .map(|&[x, y]| self.read(u32::from(x), u32::from(y)))
            .collect())
    }

    /// True only when the next two ticks with unchanged inputs are
    /// known to reproduce the entire current board. This read leaves
    /// the sample history and pending change set intact.
    #[wasm_bindgen(js_name = repeatsAfterTwo)]
    pub fn repeats_after_two(&self) -> bool {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Engine::Cells(sim) = &self.sim {
            return sim.repeats_after_two();
        }
        false
    }

    /// Copy the entire board including the held boundary inputs. The wire
    /// engine has no padded state and returns undefined.
    #[wasm_bindgen(js_name = paddedSnapshot)]
    pub fn padded_snapshot(
        &self,
        target: Option<js_sys::Uint8Array>,
    ) -> Result<Option<js_sys::Uint8Array>, String> {
        let Engine::Cells(sim) = &self.sim else {
            return Ok(None);
        };
        let cells = sim.padded_state();
        let Some(output) = target else {
            return Ok(Some(js_sys::Uint8Array::new_from_slice(cells)));
        };
        if output.length() as usize != cells.len() {
            return Err("invalid padded snapshot length".into());
        }
        output.copy_from(cells);
        Ok(Some(output))
    }

    /// One byte per interior row, set when any output is HIGH. Like
    /// paddedSnapshot, this returns undefined for the wire engine.
    #[wasm_bindgen(js_name = activeRows)]
    pub fn active_rows(&self) -> Option<Vec<u8>> {
        match &self.sim {
            Engine::Cells(sim) => Some(sim.active_rows()),
            Engine::Wires(_) => None,
        }
    }

    /// Read only when a frame is needed. No padding.
    pub fn snapshot(&self) -> Vec<u8> {
        if let Engine::Cells(sim) = &self.sim {
            return sim.snapshot();
        }
        let mut rows = Vec::with_capacity((self.width * self.height) as usize);
        for y in 1..=self.height {
            for x in 1..=self.width {
                rows.push(self.read(x, y));
            }
        }
        rows
    }

    /// Packed row-major index << 4 | output. On undefined refresh the full snapshot.
    #[wasm_bindgen(js_name = takeChanges)]
    pub fn take_changes(&mut self) -> Option<Vec<u32>> {
        match &mut self.sim {
            Engine::Wires(_) => None,
            Engine::Cells(sim) => sim.changes(),
        }
    }
}

fn ticks(count: f64) -> Result<u32, String> {
    if !(0.0..=u32::MAX as f64).contains(&count) || count.fract() != 0.0 {
        return Err("tick count must be a nonnegative u32".into());
    }
    Ok(count as u32)
}

impl EventCircuit {
    // Only shorten a batch when its entire input interval is fixed and
    // the state is already known to repeat at the start of the batch.
    fn advance(&mut self, count: u32, mut sample: impl FnMut(&Self)) {
        let rows = if count <= 2 {
            count
        } else {
            match &mut self.sim {
                Engine::Wires(sim) if sim.settled() => {
                    sim.advance_idle(count - 1);
                    1
                }
                Engine::Cells(sim) if sim.settled() => 1,
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Engine::Cells(sim) if sim.repeats_after_two() => 2,
                _ => count,
            }
        };
        for _ in 0..rows {
            self.step();
            sample(self);
        }
        if rows == 2 && count % 2 == 1 {
            // The final phase is the first sampled row. Keep both the
            // active row summary and the pending change set in sync.
            self.step();
        }
        self.ticks += u64::from(count);
    }

    #[inline]
    fn step(&mut self) {
        match &mut self.sim {
            Engine::Cells(sim) => sim.step(),
            Engine::Wires(sim) => {
                let work = sim.step();
                let area = (self.width * self.height) as usize;
                if area >= 16 && work > area / 5 {
                    self.busy += 1;
                    if self.busy >= 4 {
                        let (luts, state) = sim.materialize();
                        self.sim =
                            Engine::Cells(Frontier::resume(self.width as usize, luts, state));
                    }
                } else {
                    self.busy = 0;
                }
            }
        }
    }

    fn sites<'a>(&self, points: &'a [u16]) -> Result<&'a [[u16; 2]], String> {
        let (sites, tail) = points.as_chunks::<2>();
        if !tail.is_empty() {
            return Err("expected (x, y) pairs".into());
        }
        for &[x, y] in sites {
            self.check(u32::from(x), u32::from(y))?;
        }
        Ok(sites)
    }

    fn check(&self, x: u32, y: u32) -> Result<(), String> {
        if x == 0 || y == 0 || x > self.width || y > self.height {
            return Err("outside grid".into());
        }
        Ok(())
    }
    fn read(&self, x: u32, y: u32) -> u8 {
        let sim = match &self.sim {
            Engine::Cells(sim) => return sim.get(x as usize, y as usize),
            Engine::Wires(sim) => sim,
        };
        DIRS.iter().fold(0, |bits, &d| {
            bits | if sim.out((x as i32, y as i32), d) {
                d
            } else {
                0
            }
        })
    }
}
