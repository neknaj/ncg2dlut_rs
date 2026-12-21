import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, {EventCircuit} from "./dist/events.js";
await init({module_or_path: await readFile(new URL("./dist/events_bg.wasm", import.meta.url))});

test("bounds and input masks", () => {
  assert.throws(() => new EventCircuit(0,1,new BigUint64Array()));
  assert.throws(() => new EventCircuit(2,1,new BigUint64Array(1)));
  const grid = new EventCircuit(1,1,new BigUint64Array([0xfedcba9876543210n]));
  assert.throws(() => grid.setInput(3,1,true));
  assert.throws(() => grid.getState(0,1));
  for (const n of [-1, 1.5, NaN, Infinity, 2**32]) assert.throws(() => grid.stepN(n));
  assert.equal(grid.tick,0n);
  for (let mask=0;mask<16;mask++) {
    for (const side of [1,2,4,8]) grid.setInput(side,1,!!(mask & side));
    grid.stepN(1);
    assert.equal(grid.getState(1,1),mask);
  }
  grid.free();
});

test("a closed bidirectional wire loop remains LOW", () => {
  const wires = new BigUint64Array(4096).fill(0xaa22aa2288008800n);
  wires[0] = 0x2200220022002200n;
  wires[4095] = 0x8888888800000000n;
  const grid = new EventCircuit(wires.length,1,wires);
  grid.stepN(9000);
  assert.equal(grid.snapshot().some(Boolean),false);
  grid.free();
});

test("each tick on mixed LUTs, long wires and simultaneous inputs", () => {
  let seed = 1234;
  const next = () => seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
  const w = 131, h = 4;
  const luts = BigUint64Array.from({length:w*h},(_,i) =>
    i<w ? 0x2222222200000000n : (BigInt(next()) << 32n) | BigInt(next()));
  const grid = new EventCircuit(w,h,luts);
  let states = new Uint8Array(luts.length);
  for (let t=0;t<320;t++) {
    const bits = next() >>> 24;
    for (const dir of [1,2,4,8]) {
      for (let i=1;i<=((dir & 5) ? w : h);i++) grid.setInput(dir,i,!!(bits & dir));
    }
    states = states.map((_,i) => {
      const x = i%w;
      const input = (i<w ? bits&1 : (states[i-w]&4)>>2)
        | (x===w-1 ? bits&2 : (states[i+1]&8)>>2)
        | (i>=w*(h-1) ? bits&4 : (states[i+w]&1)<<2)
        | (x===0 ? bits&8 : (states[i-1]&2)<<2);
      return Number((luts[i] >> BigInt(4*input)) & 15n);
    });
    grid.stepN(1);
    assert.deepEqual(grid.snapshot(), states, "tick " + (t+1));
  }
  assert.equal(grid.tick,320n);
  grid.free();
});
