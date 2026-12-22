import {execFileSync} from "node:child_process";
import {homedir, tmpdir} from "node:os";
import {readFileSync} from "node:fs";
const run = (cmd, ...args) => execFileSync(cmd, args, {stdio:"inherit"});
const simd = process.argv.includes("--simd");
// Keep the optional browser build out of the portable npm artifact.
const out = simd ? "target/simd" : "dist";
const sysroot = execFileSync("rustc", ["--print", "sysroot"], {encoding:"utf8"}).trim();
const paths = [[homedir(), "build-home"], [process.cwd(), "build-src"], [sysroot, "rust"]];
run("cargo","rustc","--locked","--release","--target","wasm32-unknown-unknown","--",
    ...(simd ? ["-Ctarget-feature=+simd128"] : []),
    ...paths.map(([from,to]) => `--remap-path-prefix=${from}=${to}`));
run("wasm-bindgen","--target","web","--out-dir",out,"--out-name","events",
    "target/wasm32-unknown-unknown/release/ncg2dlut_rs.wasm");
// Include the metadata that npm adds to the files list automatically.
const {files} = JSON.parse(readFileSync("package.json", "utf8"));
const normalize = text => text.replaceAll(/\\+/g, "/").toLowerCase();
const roots = [...paths.map(([path]) => path), tmpdir()].map(normalize);
for (const path of ["package.json", "README.md", "LICENSE", ...files]) {
    const file = path.replace(/^dist\//, out + "/");
    const contents = normalize(readFileSync(file, "utf8"));
    if (roots.some(root => contents.includes(root + "/")) ||
        /(?:\b[a-z]:\/|\/(?:users|home)\/[^/\s]+\/)/.test(contents)) {
        throw new Error(`Local build path in ${file}`);
    }
}
