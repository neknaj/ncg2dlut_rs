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

test("a padded snapshot is a transferable copy with four independent input edges", () => {
  for (const Engine of [Scalar, Simd]) {
    const w=257, h=256, stride=w+2;
    const luts=new BigUint64Array(w*h).fill(0xfedcba9876543210n);
    // Constant HIGH cells cause an initial full scan, then settle.
    luts.fill(0xffffffffffffffffn,w,w*(h-1));
    const c=new Engine(w,h,luts);
    const ghosts=new Uint8Array(stride*(h+2));
    try {
      for (let i=0;i<5;i++) {
        for (const [side,n,pos,bit] of [[1,w,w,4],[2,1,stride+w+1,8],[4,1,(h+1)*stride+1,1],[8,h,h*stride,2]]) {
          const high=i===0 || !!(i&side);
          c.setInput(side,n,high);
          ghosts[pos]=high ? bit : 0;
        }
        c.stepN(1);
        const padded=c.paddedSnapshot();
        const expected=ghosts.slice(), grid=c.snapshot();
        for(let y=0;y<h;y++) expected.set(grid.subarray(y*w,(y+1)*w),(y+1)*stride+1);
        assert.deepEqual(padded,expected);
        const copy=structuredClone(padded,{transfer:[padded.buffer]});
        assert.equal(padded.byteLength,0);
        copy.fill(0);
        assert.deepEqual(c.paddedSnapshot(),expected);
        assert.throws(()=>c.paddedSnapshot(padded));
        assert.throws(()=>c.paddedSnapshot(copy.subarray(1)));
        assert.equal(c.paddedSnapshot(copy),copy);
        assert.deepEqual(copy,expected);
        const surround=new Uint8Array(copy.length+2).fill(255);
        c.paddedSnapshot(surround.subarray(1,-1));
        assert.equal(surround[0],255);
        assert.equal(surround.at(-1),255);
        assert.deepEqual(surround.subarray(1,-1),expected);
        if (i===0) assert.equal(c.takeChanges(),undefined);
      }
    } finally { c.free(); }
  }
});

test("more than 4096 unique groups use the scalar scan", () => {
  compare(256,257,tables(256*257));
});

test("full scans stop counting only after the changed-edge threshold", () => {
  const w=261, h=257, n=w*h, limit=Math.floor(n/5);
  for (const count of [limit-1,limit,limit+1,n-w]) {
    // Every cell raises its north output on tick 1. On tick 2 only the
    // prefix that inverts its southern input changes, one edge per cell.
    const luts=new BigUint64Array(n).fill(0x1111111111111111n);
    luts.fill(0x0000111100001111n,0,count);
    const sim=new Simd(w,h,luts);
    try {
      sim.stepN(1);
      assert.equal(sim.takeChanges(),undefined);
      sim.stepN(1);
      assert.deepEqual(sim.snapshot(),new Uint8Array(n).fill(1,count));
      const changes=sim.takeChanges();
      if (count>limit) assert.equal(changes,undefined);
      else assert.equal(changes.length,count);
      assert.equal(sim.takeChanges().length,0);
    } finally { sim.free(); }
  }
});

test("a busy board can return to sparse scheduling with held inputs", () => {
  const w=259, h=257;
  const luts=new BigUint64Array(w*h).fill(0xffffffffffffffffn);
  // The edge wires keep changing after the interior settles.
  luts.fill(0x2222222200000000n,0,w);
  luts.fill(0x8888888800000000n,w*(h-1));
  compare(w,h,luts);
});
