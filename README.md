# @neknaj/ncg2dlut-rs

NCG2DLUT のイベント駆動シミュレータをブラウザーで実行するための試作。Rust の [hand-cpu](https://github.com/neknaj/ncg22ncg2dlut/tree/90c7802509915cab5f96d5ecfcba9d833e2df178/hand/src) から `grid.rs`、`grid/events.rs`、`grid/kernels.rs` を収録した。MIT License、著作権者は neknaj。

## 利用方法

`npm install @neknaj/ncg2dlut-rs` で導入する。パッケージには ES モジュール、Wasm、TypeScript 型定義を収録した。Vite の例を示す。

```ts
import init, { EventCircuit } from "@neknaj/ncg2dlut-rs";
await init();
const wire = 0x2222222200000000n;
const sim = new EventCircuit(2, 1, new BigUint64Array([wire, wire]));
try {
  sim.setInput(8, 1, true);
  sim.stepN(2);
  console.log(sim.tick, sim.getState(2, 1)); // 2n, 2
} finally {
  sim.free();
}
```

LUT は外周を含めず行優先で渡す。初期出力は全セル LOW。方向は上・右・下・左の順に 1、2、4、8。境界入力の位置とセル座標は 1 起点である。入力は次の変更まで保持する。更新回数は非負の u32 で指定する。`tick` は累積 tick 数を `bigint` で返す。

開発版は幅・高さともに 1〜8,192 セルに対応する。npm 0.1.0 の上限は各辺 4,096 セル、合計 1,048,576 セルである。

開発版は回路の規模と信号の変化量から更新方式を選ぶ。どちらの方式でも同じ tick の出力は一斉に反映する。

- **配線の伝搬遅延を事前に解析する方式**　65,536 セル以下の回路で使用する。信号が配線の終端に到達する tick に、その信号を使う演算を実行する。
- **隣接セルを評価する方式**　65,536 セルを超える回路で使用する。出力が変化した辺の隣接セルを次の tick に評価する。評価対象が多いときは全セルを行順に走査し、変化が少なくなると隣接セルの評価に戻る。

16〜65,536 セルでは、境界入力を LOW とした最初の 2 tick の変化量も調べる。両方の tick で出力が変化するセル数がそれぞれ全体の 1/5 を超えるときは、最初から隣接セルを評価する方式を選ぶ。配線を事前に解析した場合も、1 tick に評価したノード数が 4 tick 連続で全セル数の 1/5 を超えると、配線を伝搬中の信号と境界入力を復元して隣接セルを評価する方式に移行する。

開発版の `takeChanges()` は前回の呼び出し以降に出力が変わった各セルの現在値を `Uint32Array` で返す。各要素の上位28ビットは0起点の行優先インデックス、下位4ビットは現在出力である。変化が多い場合や、配線の伝搬遅延を事前に解析する回路では `undefined` を返す。この場合は `snapshot()` で全体を更新する。

`getState(x, y)` は指定セルの4方向出力を返す。開発版の `getStates(points)` には、1起点の座標を `Uint16Array.of(x1, y1, x2, y2, …)` の順に渡す。戻り値は指定順に出力を並べた `Uint8Array` である。どちらの操作も tick と `takeChanges()` の差分を維持する。

開発版の `stepSamples(count, points)` は境界入力を固定して `count` tick 進め、各 tick の更新直後に `getStates(points)` と同じ順で出力を記録する。戻り値は各 tick の記録を時系列に連結した `Uint8Array` である。1 回の上限は 65,535 tick、観測点数と tick 数の積は 65,536 までとする。引数の検査は最初の更新前に完了する。`takeChanges()` で取得できる差分は `stepN(count)` と一致する。

`snapshot()` は全セルの出力を1セル1バイトの `Uint8Array` として行優先で返す。全体の走査を要するため、描画時に呼び出す。連続実行には `stepN` を用いる。途中の値を記録する場合は1 tick ごとに観測する。

開発版の `paddedSnapshot(target?)` は、65,536セルを超える回路で外周の入力を含む盤面のコピーを返す。配列の長さは `(width + 2) * (height + 2)`、セル `(x, y)` の添字は `y * (width + 2) + x` である。同じ長さの `Uint8Array` を指定すると、その配列に書き込んで返す。65,536セル以下の回路では `undefined` を返す。

### WebAssembly SIMD 版

`npm run build:simd` で `target/simd/` に生成する。通常版と同じ API を備える。npm パッケージには通常版を収録する。

全セルの走査が2回目に達した時点で、各行を左端から16セルずつ区切り、同じ LUT の並びに共通の番号を割り当てる。各組の16個の LUT を入力値ごとに並べ替え、16セル分の出力を並列に選択する。行末の16セル未満の部分は逐次処理する。組の種類が4,096を超える回路では通常版の走査方法を使用する。

並列処理時には、外周を含む次状態用の配列を1バイト/セル、組の番号を2バイト/組、並べ替えた LUT を128バイト/種類使用する。更新対象が少ない tick には、通常版と同じ差分更新を行う。

## 適用範囲

LUT を変更するときは再構築し、初期状態から開始する。配線を事前に解析する方式では、長い配線や閉路があると解析時間が増大する。回路の規模や信号の変化頻度に応じて、初期化時間、更新時間、観測時間を個別に計測する。CPU 固有の主記憶、レジスタファイル、UART のモデルはホスト側で実装する。

## ビルドとローカル配布

リポジトリで Rust の `wasm32-unknown-unknown` ターゲット、wasm-bindgen-cli 0.2.129、Node.js を使用する。

```sh
npm test
npm pack
```

生成したアーカイブは `npm install ./neknaj-ncg2dlut-rs-0.1.0.tgz` で導入できる。依存ライブラリの著作権表示とライセンスは `THIRD_PARTY_NOTICES.txt` に収録した。
