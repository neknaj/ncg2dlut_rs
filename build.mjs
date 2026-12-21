import {execFileSync} from "node:child_process";
const run = (cmd, ...args) => execFileSync(cmd, args, {stdio:"inherit"});
run("cargo","build","--locked","--release","--target","wasm32-unknown-unknown");
run("wasm-bindgen","--target","web","--out-dir","dist","--out-name","events",
    "target/wasm32-unknown-unknown/release/ncg2dlut_rs.wasm");
