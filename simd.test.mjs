import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import initScalar, {EventCircuit as Scalar} from "./dist/events.js";
import initSimd, {EventCircuit as Simd} from "./target/simd/events.js";

await initScalar({module_or_path: await readFile(new URL("./dist/events_bg.wasm", import.meta.url))});
await initSimd({module_or_path: await readFile(new URL("./target/simd/events_bg.wasm", import.meta.url))});

// Neither engine knows the other's state. Compare both the full output
// and the view reconstructed by an incremental consumer.
function compare(width, height, luts) {
  const engines = [new Scalar(width, height, luts), new Simd(width, height, luts)];
  const frame = new Uint8Array(luts.length);
  try {
    for (let t=0; t<24; t++) {
      for (const sim of engines) {
        for (const side of [1,2,4,8]) {
          const size = (side & 5) ? width : height;
          sim.setInput(side, 1, !!(t & side));
          sim.setInput(side, size, !(t & side));
          sim.setInput(side, 1 + (t*31 % size), t%3 === 0);
        }
        sim.stepN(t%5 === 3 ? 4 : 1);
      }
      const expected = engines[0].snapshot();
      assert.deepEqual(engines[1].snapshot(), expected);
      const points = Uint16Array.of(width,height,1,1,width,1,1,height);
      assert.deepEqual(engines[1].getStates(points),
        Uint8Array.of(expected.at(-1),expected[0],expected[width-1],expected.at(-width)));
      if (t%3 === 0) continue;
      const changes = engines[1].takeChanges();
      assert.deepEqual(changes, engines[0].takeChanges());
      if (changes) for (const c of changes) frame[c >>> 4] = c & 15;
      else frame.set(engines[1].snapshot());
      assert.deepEqual(frame, expected);
      assert.equal(engines[1].takeChanges().length,0);
    }
  } finally {
    for (const sim of engines) sim.free();
  }
}

function tables(n) {
  let seed=1254;
  const next=()=>BigInt(seed=(Math.imul(1664525,seed)+1013904223)>>>0);
  return BigUint64Array.from({length:n},()=>next()<<32n | next());
}

test("SIMD rows, partial rows, held inputs and pending updates", () => {
  const palette = tables(512);
  for (const w of [9,16,17,31,32,255,257,8191,8192]) {
    const h = Math.floor(65536/w)+1;
    const luts = BigUint64Array.from({length:w*h},(_,i)=>palette[i % palette.length]);
    compare(w,h,luts);
  }
});

test("more than 4096 unique groups use the scalar scan", () => {
  compare(256,257,tables(256*257));
});

test("a busy board can return to sparse scheduling with held inputs", () => {
  const w=259, h=257;
  const luts=new BigUint64Array(w*h).fill(0xffffffffffffffffn);
  // The edge wires keep changing after the interior settles.
  luts.fill(0x2222222200000000n,0,w);
  luts.fill(0x8888888800000000n,w*(h-1));
  compare(w,h,luts);
});
