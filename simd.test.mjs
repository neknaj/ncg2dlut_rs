import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import initScalar, {EventCircuit as Scalar} from "./dist/events.js";
import initSimd, {EventCircuit as Simd} from "./target/simd/events.js";

await initScalar({module_or_path: await readFile(new URL("./dist/events_bg.wasm", import.meta.url))});
await initSimd({module_or_path: await readFile(new URL("./target/simd/events_bg.wasm", import.meta.url))});

for (const Engine of [Scalar, Simd]) {
  test("sparse LUTs match flat tables across padded word and row boundaries", () => {
    for (const [w,h] of [[1,1],[1,137],[131,1],[61,12],[62,12],[63,12],[65,9],[257,256]]) {
      const luts=new BigUint64Array(w*h);
      const entries=[];
      let seed=0xc0181;
      function next() {
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        return seed;
      }
      const probes=[];
      // Reverse order, separated pages and several entries in one page.
      for(let i=w*h-1;i>=0;i--) {
        const edge=i<w || i>=(h-1)*w || i%w===0 || i%w===w-1;
        if (!edge && (w*h>1000 || next()%4)) continue;
        const lo=next(),hi=next();
        entries.push(i,lo,hi);
        luts[i]=BigInt(lo) | BigInt(hi)<<32n;
        if (probes.length<32) probes.push(i%w+1,Math.floor(i/w)+1);
      }
      const points=Uint16Array.of(1,1,w,h,Math.ceil(w/2),Math.ceil(h/2),...probes);
      const a=Engine.fromSparse(w,h,Uint32Array.from(entries));
      const b=new Engine(w,h,luts);
      const visible=new Uint8Array(w*h);
      try {
        for(const n of [0,1,2,3,17,64,1,129,2,65]) {
          for(const side of [1,2,4,8]){
            const index=1+next()%((side&5)?w:h),high=(next()>>>17&1)===1;
            a.setInput(side,index,high);
            b.setInput(side,index,high);
          }
          const actual=a.stepSamples(n,points);
          for(let i=0;i<n;i++) {
            b.stepN(1);
            const offset=i*points.length/2;
            assert.deepEqual(actual.subarray(offset,offset+points.length/2),b.getStates(points));
          }
          assert.equal(a.tick,b.tick);
          const changes=a.takeChanges();
          if(changes) for (const change of changes) visible[change>>>4]=change&15;
          else visible.set(a.snapshot());
          assert.deepEqual(visible,b.snapshot());
          assert.deepEqual(a.snapshot(),visible);
          assert.deepEqual(a.takeChanges(),new Uint32Array());
        }
      } finally {a.free();b.free();}
    }
  });
  test("sparse layout accepts an empty table and rejects malformed entries", () => {
    const a=Engine.fromSparse(513,257,new Uint32Array());
    try {
      a.setInput(1,513,true);
      a.stepN(65535);
      assert.deepEqual(a.takeChanges(),new Uint32Array());
      assert.ok(a.snapshot().every(v=>v===0));
      assert.equal(a.paddedSnapshot()[513],4);
    } finally {a.free();}
    for(const [w,h,entries] of [
      [0,1,[]],[1,8193,[]],[2,2,[1,2]],[2,2,[4,0,1]],
      [2,2,[3,0,0]],[2,2,[3,1,0,3,0,1]],[1,1,[0,1,0,0,2,0]]
    ])assert.throws(()=>Engine.fromSparse(w,h,Uint32Array.from(entries)));
  });

  test("incremental LUT loading validates bounds and preserves order and high bits", () => {
    assert.throws(()=>Engine.beginLuts(8193,1));
    assert.throws(()=>Engine.beginLuts(1,0));
    const short=Engine.beginLuts(2,1);
    short.append(BigUint64Array.of(0n));
    assert.throws(()=>short.finish());
    const w=1025,h=257;
    const words=BigUint64Array.from({length:w*h},(_,i)=>[0xffffffffffffffffn,0n,0x8000000000000001n,0x2222222200000000n][i%4]);
    const input=Engine.beginLuts(w,h);
    const head=words.slice(0,17);
    input.append(new BigUint64Array());
    input.append(head);
    head.fill(0n);
    assert.throws(()=>input.append(words));
    input.append(words.subarray(17,262144));
    input.append(words.subarray(262144));
    const actual=input.finish();
    const expected=new Engine(w,h,words);
    try {
      for(const n of [1,2,3,5]){
        for(const g of [actual,expected]){
          g.setInput(8,h,n!==2);
          g.stepN(n);
        }
        assert.deepEqual(actual.snapshot(),expected.snapshot());
        assert.deepEqual(actual.takeChanges(),expected.takeChanges());
      }
    }finally{ actual.free();expected.free(); }
  });

  test("choose a scheduler from activity, not occupancy alone", () => {
    const n=65536;
    const luts=new BigUint64Array(n);
    for (const dense of [false,true]) {
      for (let i=0; i<n; i++) luts[i]=dense
        ? i%2 ? 0x00000000ffffffffn : 0x00ff00ff00ff00ffn
        : 0xffffffffffffffffn;
      const sim=new Engine(256,256,luts);
      try {
        assert.equal(!!sim.paddedSnapshot(),dense);
        sim.stepN(2);
        assert.equal(sim.snapshot().every(v=>v===(dense?0:15)),true);
      } finally { sim.free(); }
    }
  });

  test("switch after sustained activity without losing pulses in either direction", () => {
    const w=256, h=3;
    const luts=new BigUint64Array(w*h);
    // Top row oscillates only when the corresponding top pins are HIGH.
    // The other two rows carry long pulses in opposite directions.
    for (let x=0;x<w;x++) for (let i=1;i<16;i+=2)
      if (!(i & (x%2 ? 8 : 2))) luts[x]|=15n<<BigInt(4*i);
    luts.fill(0x2222222200000000n,w,2*w);
    luts.fill(0x8800880088008800n,2*w);
    const sim=new Engine(w,h,luts);
    const pulse=t=>Number((t%7)===0 || (t%13)<3);
    const train=t=>Number((t%5)===0 || (t%11)>8);
    const start=305;
    try {
      for (let t=0;t<start;t++) {
        sim.setInput(8,2,!!pulse(t));
        sim.setInput(2,3,!!train(t));
        sim.stepN(1);
      }
      assert.equal(sim.paddedSnapshot(),undefined);
      for (let x=1;x<=w;x++) sim.setInput(1,x,true);
      sim.setInput(8,2,true);
      sim.setInput(2,3,false);
      sim.stepN(3);
      assert.equal(sim.paddedSnapshot(),undefined);
      const points=Uint16Array.of(1,1,w,1,w,2,1,3);
      const observed=sim.stepSamples(9,points);
      for (let j=0;j<9;j++) {
        const t=start+4+j-w, high=j%2 ? 15 : 0;
        assert.deepEqual(observed.slice(4*j,4*j+4),Uint8Array.of(high,high,2*pulse(t),8*train(t)));
      }
      const padded=sim.paddedSnapshot();
      assert.equal(padded[1],4);
      assert.equal(padded[2*(w+2)],2);
      assert.equal(sim.takeChanges(),undefined);
      assert.equal(sim.tick,BigInt(start+12));
      for (let k=12;k<=w+2;k++) {
        const state=sim.snapshot();
        for (let i=0;i<w;i++) {
          assert.equal(state[i],k%2?15:0);
          assert.equal(state[w+i],i<k ? 2 : 2*pulse(start+k-1-i));
          assert.equal(state[3*w-1-i],i<k ? 0 : 8*train(start+k-1-i));
        }
        sim.stepN(1);
      }
    } finally {sim.free();}
  });

  test("sampled steps preserve every tick, held inputs, final state and pending changes", () => {
    for (const [w,h] of [[1,1],[90,1],[257,256]]) {
      const luts = new BigUint64Array(w*h);
      luts.fill(0x2222222200000000n,0,w);
      if (h>1) {
        luts[w] = 0x00ff00ff00ff00ffn;
        luts[w+1] = 0x00000000ffffffffn;
      }
      const a=new Engine(w,h,luts), b=new Engine(w,h,luts);
      const points=Uint16Array.of(w,1,1,h,1,1,w,1);
      try {
        for (const n of [0,1,10,2,77,511,512,513,1025]) {
          for (const grid of [a,b]) grid.setInput(8,1,n%2===1);
          const expected=new Uint8Array(n*4);
          for (let i=0;i<n;i++) {
            b.stepN(1);
            expected.set(b.getStates(points),4*i);
          }
          assert.deepEqual(a.stepSamples(n,points),expected);
          assert.equal(a.tick,b.tick);
          assert.deepEqual(a.snapshot(),b.snapshot());
          assert.deepEqual(a.takeChanges(),b.takeChanges());
        }
      } finally { a.free(); b.free(); }
    }
  });
  test("batches resume after idle intervals and keep all in-flight wire pulses", () => {
    // Around the wheel size boundaries, including long (history-based)
    // wires. In the second row a gate consumes the delayed wire.
    for (const w of [1,14,15,16,63,64,65,129]) {
      const luts=new BigUint64Array(w*2).fill(0x2222222200000000n);
      luts[2*w-1]=0x00000000ffffffffn;
      const a=new Engine(w,2,luts), b=new Engine(w,2,luts);
      const points=Uint16Array.of(1,1,w,1,w,2,1,2);
      try {
        for (const [high,n] of [[false,400],[false,93],[true,1],[false,2],
                                [false,2*w+7],[true,w+2],[true,381],[false,257]]) {
          for (const g of [a,b]) for (const y of [1,2]) g.setInput(8,y,high);
          const actual=a.stepSamples(n,points);
          for (let j=0;j<n;j++) {
            b.stepN(1);
            assert.deepEqual(actual.subarray(j*4,j*4+4),b.getStates(points));
          }
          assert.equal(a.tick,b.tick);
          assert.deepEqual(a.snapshot(),b.snapshot());
        }
      } finally { a.free(); b.free(); }
    }
  });
  test("quiet frontier keeps pending edits until read and wakes on each input", () => {
    const w=257,h=256;
    const luts=new BigUint64Array(w*h);
    luts[0]=0x2222222200000000n;
    const a=new Engine(w,h,luts);
    try {
      for (const high of [true,false,true]) {
        a.setInput(8,1,high);
        a.stepN(1);
        a.stepN(127);
        const rows=a.stepSamples(65535,Uint16Array.of(1,1));
        assert.ok(rows.every(v=>v===(high ? 2 : 0)));
        assert.deepEqual(a.takeChanges(),Uint32Array.of(high ? 2 : 0));
        assert.deepEqual(a.takeChanges(),new Uint32Array());
      }
      assert.equal(a.tick,3n*(128n+65535n));
    } finally { a.free(); }
  });
  test("validate an entire sample batch before advancing", () => {
    const a=new Engine(1,1,new BigUint64Array([15n]));
    try {
      const points=Uint16Array.of(1,1,1,1);
      for (const n of [-1,1.5,NaN,Infinity,32769,65536]) assert.throws(()=>a.stepSamples(n,points));
      assert.throws(()=>a.stepSamples(65536,new Uint16Array()));
      for (const p of [[1],[1,1,1,2],[1,0],[0,1]]) assert.throws(()=>a.stepSamples(2,Uint16Array.from(p)));
      assert.equal(a.tick,0n);
      assert.equal(a.getState(1,1),0);
      assert.equal(a.stepSamples(32768,points).length,65536);
      assert.deepEqual(a.stepSamples(65535,new Uint16Array()),new Uint8Array());
      assert.equal(a.tick,98303n);
    } finally { a.free(); }
  });
}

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
      const flags = engines[1].activeRows();
      if (flags) {
        assert.deepEqual(flags, Uint8Array.from({length:height}, (_,y)=>
          Number(expected.subarray(y*width,(y+1)*width).some(Boolean))));
      }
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

test("each partial vector matches the scalar engine at both row boundaries", () => {
  for (let w=17;w<32;w++) compare(w,33,tables(w*33));
});

test("affine forms and a single nonlinear entry match scalar LUTs", () => {
  for (const w of [64,65,79,257]) {
    const h=Math.floor(65536/w)+1, luts=new BigUint64Array(w*h);
    // Vary the constant and all four coefficients across SIMD lanes.
    for (let i=0;i<128;i++) {
      let table=0n;
      const coefficients=[i&15,(i>>2)&15,15-(i&15),((i+5)*7)&15];
      for (let input=0;input<16;input++) {
        let value=(i*13)&15;
        for (const [bit,m] of coefficients.entries()) if (input & (1<<bit)) value^=m;
        table|=BigInt(value)<<BigInt(input*4);
      }
      luts[i]=table;
    }
    for (let i=128;i<luts.length;i++) luts[i]=luts[i%128];
    compare(w,h,luts);
  }
  // The missing high nibble is the only evidence against a constant
  // function. Its four neighbours all drive HIGH on the first tick.
  const w=260,h=257;
  const luts=new BigUint64Array(w*h).fill(0xffffffffffffffffn);
  luts[2*w+w-2]=0x0fffffffffffffffn;
  compare(w,h,luts);
});

test("active rows exclude ghosts and preserve the pending changes", () => {
  for (const Engine of [Scalar, Simd]) {
    const wire=new Engine(1,1,new BigUint64Array(1));
    try { assert.equal(wire.activeRows(),undefined); } finally { wire.free(); }
    for (const w of [9,63,64,65,129,256,257]) {
      const h=Math.floor(65536/w)+1;
      const luts=new BigUint64Array(w*h);
      for (let y=0;y<h;y+=2) {
        const x=(w-1-(y/2)%w);
        luts[y*w+x]=0x1111111111111111n<<BigInt((y/2)%4);
      }
      const circuit=new Engine(w,h,luts);
      try {
        circuit.setInput(1,1,true);
        circuit.setInput(2,2,true);
        circuit.setInput(4,w,true);
        circuit.setInput(8,h,true);
        assert.deepEqual(circuit.activeRows(),new Uint8Array(h));
        circuit.stepN(1);
        const expected=Uint8Array.from({length:h},(_,y)=>1-(y%2));
        const rows=circuit.activeRows();
        assert.deepEqual(rows,expected);
        rows.fill(0);
        assert.deepEqual(circuit.activeRows(),expected);
        assert.equal(circuit.takeChanges().length,Math.ceil(h/2));
        assert.equal(circuit.takeChanges().length,0);
      } finally { circuit.free(); }
    }
  }
});

function togglers(w,h) {
  const luts=new BigUint64Array(w*h);
  for (let y=0;y<h;y++) for (let x=0;x+1<w;x+=2) {
    luts[y*w+x]=0x00ff00ff00ff00ffn;
    luts[y*w+x+1]=0x00000000ffffffffn;
  }
  return luts;
}

test("a four-tick oscillator at the very end prevents two-tick reuse", () => {
  for (const w of [16,17,18,31,32,33,65,79,257]) {
    const h=13, luts=togglers(w,h);
    // Everything else repeats every other tick. These two cells are in
    // the last column, including widths with a one-cell scalar tail.
    luts[w*(h-1)-1]=0x0000ffff0000ffffn;
    luts[w*h-1]=0xf0f0f0f0f0f0f0f0n;
    const sim=new Simd(w,h,luts);
    try {
      // Cover repeated attempts, including the saved mismatch.
      for (let t=0;t<273;t++) {
        sim.stepN(1);
        assert.equal(sim.repeatsAfterTwo(),false);
        assert.equal(sim.getState(w,h-1),[15,15,0,0][t%4]);
        assert.equal(sim.getState(w,h),[0,15,15,0][t%4]);
      }
    } finally { sim.free(); }
  }
});

test("two-tick confirmation covers both phases and expires on an input edge", () => {
  const w=64,h=31;
  const luts=togglers(w,h);
  const sim=new Simd(w,h,luts);
  try {
    assert.equal(sim.repeatsAfterTwo(),false);
    sim.stepN(12);
    assert.equal(sim.repeatsAfterTwo(),true);
    const first=sim.paddedSnapshot();
    sim.stepN(1);
    const second=sim.paddedSnapshot();
    assert.notDeepEqual(first,second);
    assert.equal(sim.repeatsAfterTwo(),true);
    sim.setInput(8,h,false);
    assert.equal(sim.repeatsAfterTwo(),true);
    sim.stepN(1);
    assert.deepEqual(sim.paddedSnapshot(),first);
    assert.equal(sim.takeChanges(),undefined);
    assert.deepEqual(sim.takeChanges(),new Uint32Array());
    sim.setInput(8,h,true);
    assert.equal(sim.repeatsAfterTwo(),false);
    sim.stepN(12);
    assert.equal(sim.repeatsAfterTwo(),true);
    sim.setInput(8,h,false);
    assert.equal(sim.repeatsAfterTwo(),false);
  } finally { sim.free(); }
});

test("repeated batches preserve odd tails, absolute time and dirty flags", () => {
  const w=32,h=17;
  const g=new Simd(w,h,togglers(w,h));
  try {
    g.stepN(8);
    assert.equal(g.repeatsAfterTwo(),true);
    let time=8;
    for (const n of [0,1,2,3,4,63,64,511,512,513,65535]) {
      const rows=g.stepSamples(n,Uint16Array.of(w,h));
      assert.equal(rows.length,n);
      assert.ok(rows.every((v,i)=>v===15*((time+i+1)%2)));
      time+=n;
      assert.equal(g.tick,BigInt(time));
      assert.equal(g.getState(1,1),15*(time%2));
      assert.equal(g.takeChanges(),undefined);
      assert.deepEqual(g.takeChanges(),new Uint32Array());
      g.stepN(n+3);
      time+=n+3;
      assert.equal(g.tick,BigInt(time));
      assert.equal(g.getState(w,h),15*(time%2));
      assert.ok(g.activeRows().every(v=>v===time%2));
    }
    assert.deepEqual(g.stepSamples(47,new Uint16Array()),new Uint8Array());
    assert.equal(g.tick,BigInt(time+47));
    assert.equal(g.getState(1,1),15*((time+47)%2));
  } finally { g.free(); }
});

test("repeated dense frames preserve every sample and react to input changes", () => {
  const w=65,h=21, luts=togglers(w,h);
  // The last row holds a pulse in flight after the external input drops.
  luts.fill(0x2222222200000000n,w*(h-1));
  const engines=[new Scalar(w,h,luts),new Simd(w,h,luts)];
  const points=Uint16Array.of(1,1,2,1,1,h,2,h,w-1,h,w,h);
  try {
    for(const [level,steps] of [[false,513],[true,1],[false,2],[false,w-2],
        [false,4],[true,78],[true,128],[false,72],[true,1],[false,133]]) {
      for (const sim of engines) sim.setInput(8,h,level);
      const samples=engines.map(sim=>sim.stepSamples(steps,points));
      assert.deepEqual(samples[1],samples[0]);
      assert.deepEqual(engines[1].paddedSnapshot(),engines[0].paddedSnapshot());
      assert.deepEqual(engines[1].activeRows(),engines[0].activeRows());
      assert.deepEqual(engines[1].takeChanges(),engines[0].takeChanges());
      assert.equal(engines[1].tick,engines[0].tick);
    }
  } finally { for (const sim of engines) sim.free(); }
});

test("dense reuse survives a pause for sparse updates and resumption", () => {
  const w=66, h=2, luts=new BigUint64Array(w*h);
  // A HIGH on the top pins stops the oscillator pairs. A separate row
  // continues to carry isolated pulses while the frontier is sparse.
  for(let x=0;x<w;x++) for(let i=0;i<16;i+=2)
    if(!(i & (x%2 ? 8 : 2))) luts[x]|=15n<<BigInt(4*i);
  luts.fill(0x2222222200000000n,w);
  const engines=[new Scalar(w,h,luts),new Simd(w,h,luts)];
  try {
    for(const [stop,pulse,steps] of [[false,false,67],[true,false,5],
        [true,true,1],[true,false,4],[false,false,2],[false,false,59],
        [false,false,9],[false,false,512],[true,false,3],[false,false,129]]) {
      for (const sim of engines) {
        for (let i=1;i<=w;i++) sim.setInput(1,i,stop);
        sim.setInput(8,h,pulse);
        sim.stepN(steps);
      }
      assert.deepEqual(engines[1].paddedSnapshot(),engines[0].paddedSnapshot());
      assert.deepEqual(engines[1].activeRows(),engines[0].activeRows());
      assert.deepEqual(engines[1].takeChanges(),engines[0].takeChanges());
      assert.equal(engines[1].tick,engines[0].tick);
    }
  } finally { for(const sim of engines) sim.free(); }
});

test("dense SIMD row summaries include the right-aligned and single-cell tails", () => {
  for (const w of [64,65,66,79,257]) {
    const h=24, luts=togglers(w,h);
    for (let y=0;y<h;y+=3) {
      // One oscillating row, one with a single HIGH at its last cell,
      // and one LOW row. The first row keeps the dense scheduler busy.
      luts.fill(0n,(y+1)*w,(y+3)*w);
      luts[(y+2)*w-1]=0x1111111111111111n;
    }
    const sim=new Simd(w,h,luts);
    try {
      for (let t=1;t<=8;t++) {
        sim.stepN(1);
        assert.deepEqual(sim.activeRows(),Uint8Array.from({length:h},(_,y)=>
          y%3===0 ? t%2 : Number(y%3===1)));
      }
    } finally { sim.free(); }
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

test("direct SIMD groups match scalar rows on both sides of the palette limit", () => {
  for (const [w,h] of [[256,256],[256,257],[257,257],[259,257],[31,4097]])
    compare(w,h,tables(w*h));
});

test("partial rows stay correct when only the complete vectors fit the palette", () => {
  compare(25,3000,tables(25*3000));
});

test("direct SIMD rows can return to sparse updates with the original LUTs", () => {
  const w=259,h=257, luts=tables(w*h);
  // Tick 1 raises all four outputs. Tick 2 leaves only the north
  // output HIGH. On tick 3 the bottom row alone sees input zero.
  for (let i=0;i<luts.length;i++) {
    const x=i%w, y=Math.floor(i/w);
    const mask=(y>0?1:0)|(x<w-1?2:0)|(y<h-1?4:0)|(x>0?8:0);
    const shift=BigInt(4*mask);
    luts[i]=(luts[i]&~(15n<<shift)&~(15n<<16n))|(1n<<shift)|(1n<<16n)|15n;
  }
  const a=new Scalar(w,h,luts), b=new Simd(w,h,luts);
  try {
    for(const sim of [a,b]) {
      sim.stepN(2);
      assert.equal(sim.takeChanges(),undefined);
      assert(sim.snapshot().every(v=>v===1));
      sim.stepN(1);
      assert.equal(sim.takeChanges().length,w);
      assert.deepEqual(sim.snapshot(),new Uint8Array(w*h).fill(1).fill(15,w*(h-1)));
    }
    for(let i=0;i<12;i++) {
      for (const sim of [a,b]) {
        sim.setInput(4, w-i, true);
        sim.stepN(1);
      }
      assert.deepEqual(b.takeChanges(),a.takeChanges());
      assert.deepEqual(b.snapshot(),a.snapshot());
    }
  } finally { a.free(); b.free(); }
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
