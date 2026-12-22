import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, {EventCircuit} from "./dist/events.js";
await init({module_or_path: await readFile(new URL("./dist/events_bg.wasm", import.meta.url))});

test("bounds and input masks", () => {
  assert.throws(() => new EventCircuit(8193,1,new BigUint64Array(8193)));
  assert.throws(() => new EventCircuit(0,1,new BigUint64Array()));
  assert.throws(() => new EventCircuit(2,1,new BigUint64Array(1)));
  const grid = new EventCircuit(1,1,new BigUint64Array([0xfedcba9876543210n]));
  assert.equal(grid.paddedSnapshot(),undefined);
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

test("reading a group preserves coordinate order, tick and pending changes", () => {
  for (const [w,h] of [[2,2],[8192,9]]) {
    const luts = new BigUint64Array(w*h);
    luts[0] = 0x2222222200000000n;
    luts[w*h-1] = 0xaaaaaaaaaaaaaaaan;
    const grid = new EventCircuit(w,h,luts);
    try {
      const points = Uint16Array.of(w,h,1,1,1,h,w,h);
      assert.deepEqual(grid.getStates(points), new Uint8Array(4));
      grid.setInput(8,1,true);
      grid.stepN(1);
      const first = grid.getStates(points);
      assert.deepEqual(first,Uint8Array.of(10,2,0,10));
      assert.deepEqual(grid.getStates(new Uint16Array()),new Uint8Array());
      for (const bad of [[1],[1,1,w+1,h],[0,h],[w,0],[1,h+1]]) {
        assert.throws(() => grid.getStates(Uint16Array.from(bad)));
      }
      assert.equal(grid.tick,1n);
      // Only getStates follows the caller's order. Changes follow discovery order.
      if (w*h>65536) assert.deepEqual(grid.takeChanges().sort(),Uint32Array.of(2,(w*h-1)*16+10));
      grid.setInput(8,1,false);
      grid.stepN(1);
      assert.deepEqual(grid.getStates(points),Uint8Array.of(10,0,0,10));
      assert.deepEqual(first,Uint8Array.of(10,2,0,10));
    } finally { grid.free(); }
  }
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

for (const [w,h,ticks] of [[131,4,320],[257,256,32]]) {
test(`each tick on mixed LUTs, long wires and simultaneous inputs (${w}x${h})`, () => {
  let seed = 1234;
  const next = () => seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
  const luts = BigUint64Array.from({length:w*h},(_,i) =>
    i<w ? 0x2222222200000000n : (BigInt(next()) << 32n) | BigInt(next()));
  const grid = new EventCircuit(w,h,luts);
  let states = new Uint8Array(luts.length);
  const frame = states.slice();
  for (let t=0;t<ticks;t++) {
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
    const changes = grid.takeChanges();
    if (changes) for (const c of changes) frame[c >>> 4] = c & 15;
    else frame.set(grid.snapshot());
    assert.deepEqual(frame, states);
  }
  assert.equal(grid.tick,BigInt(ticks));
  grid.free();
});
}

test("frontier deduplicates toggles and preserves wire delays across rows", () => {
  const w=8192, h=9;
  const luts = new BigUint64Array(w*h).fill(0x2222222200000000n);
  const grid = new EventCircuit(w,h,luts);
  grid.setInput(8,1,true);
  grid.stepN(1);
  grid.setInput(8,1,false);
  grid.stepN(w-1);
  assert.equal(grid.getState(w,1),2);
  assert.equal(grid.getState(1,2),0);
  assert.equal(grid.takeChanges().length,w);
  grid.stepN(1);
  assert.deepEqual(grid.takeChanges(), Uint32Array.of((w-1)<<4));
  assert.equal(grid.getState(1,2),0);
  assert.equal(grid.takeChanges().length,0);
  grid.free();
});

test("sparse, full and sparse updates preserve pending changes and edge inputs", () => {
  const w=258, h=260;
  const luts = new BigUint64Array(w*h);
  // The top wire is isolated. Below it the centers of 3x3 tiles light their
  // neighbors after one tick, then the remaining cells after one more tick.
  luts.fill(0x2222222200000000n,0,w);
  luts.fill(0xfffffffffffffff0n,2*w);
  for (let y=3;y<h;y+=3) for (let x=1;x<w;x+=3) luts[y*w+x] = 0xffffffffffffffffn;
  for (const delayed of [false,true]) {
    const grid = new EventCircuit(w,h,luts);
    const expected = new Uint8Array(w*h);
    const frame = expected.slice();
    for (let tick=1;tick<=6;tick++) {
      if (tick===4) grid.setInput(8,1,true);
      if (tick===5) grid.setInput(8,1,false);
      grid.stepN(1);
      if (tick<=3) {
        for (let y=2;y<h;y++) for (let x=0;x<w;x++) {
          if (tick>Math.abs(x%3-1)+Math.abs((y-2)%3-1)) expected[y*w+x] = 15;
        }
      } else {
        expected.fill(0,0,w);
        expected[tick-4] = 2;
      }
      assert.deepEqual(grid.snapshot(),expected);
      if (delayed && tick<4) continue;
      const changes = grid.takeChanges();
      if (tick===1) assert.equal(changes.length,w*(h-2)/9);
      if (tick===2 || (delayed && tick===4)) assert.equal(changes,undefined);
      if (tick===4 && !delayed) assert.deepEqual(changes,Uint32Array.of(2));
      if (tick>=5) assert.equal(changes.length,2);
      if (changes) for (const c of changes) frame[c >>> 4] = c & 15;
      else frame.set(grid.snapshot());
      assert.deepEqual(frame,expected);
      assert.equal(grid.takeChanges().length,0);
    }
    grid.stepN(w);
    assert.equal(grid.getState(w,1),0);
    grid.takeChanges();
    grid.stepN(1);
    assert.equal(grid.takeChanges().length,0);
    grid.free();
  }
});

test("full scans preserve held corner inputs and report an unchanged tick", () => {
  const w=264, h=249;
  const luts = new BigUint64Array(w*h).fill(0xffffffffffffffffn);
  const corners = [0,w-1,w*h-1,w*(h-1)];
  for (const i of corners) luts[i] = 0xfedcba9876543210n;
  const grid = new EventCircuit(w,h,luts);
  for (const side of [1,2,4,8]) {
    grid.setInput(side,1,true);
    grid.setInput(side,(side&5) ? w : h,true);
  }
  grid.stepN(1);
  const first = grid.snapshot();
  assert.deepEqual(corners.map(i=>first[i]),[9,3,6,12]);
  assert.equal(grid.takeChanges(),undefined);
  grid.stepN(1);
  assert.equal(grid.takeChanges().length,4);
  assert.ok(grid.snapshot().every(v=>v===15));
  grid.free();

  const steady = new EventCircuit(w,h,luts.fill(0xffffffffffffffffn));
  steady.stepN(1);
  assert.equal(steady.takeChanges(),undefined);
  steady.stepN(1);
  assert.equal(steady.takeChanges().length,0);
  assert.ok(steady.snapshot().every(v=>v===15));
  steady.free();
});
