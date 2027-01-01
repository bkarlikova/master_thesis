// Assembles add_tensors.wat, then tests its exported functions.
// Usage: node wat_scripts/run_add_tensors.mjs

import { readFileSync } from "node:fs";
import wabtInit from "wabt";

const watPath = new URL("./add_tensors.wat", import.meta.url);
const BYTES_PER_FLOAT = 4;

async function assemble(path) {
  const wabt = await wabtInit();
  let parsed;
  try {
    parsed = wabt.parseWat(path.pathname, readFileSync(path, "utf8"));
    parsed.validate();
    return parsed.toBinary({}).buffer;
  } catch (error) {
    // Without this, Node prints the minified wabt source line with the stack trace.
    console.error(error.message);
    process.exit(1);
  } finally {
    parsed?.destroy();
  }
}

let failures = 0;
function check(name, passed, details) {
  console.log(`${passed ? "PASS" : "FAIL"}  ${name}${passed ? "" : `\n      ${details}`}`);
  if (!passed) failures++;
}

const { instance } = await WebAssembly.instantiate(await assemble(watPath));
const { memory, add } = instance.exports;

const sum = add(1.5, 2);
check("add(1.5, 2) = 3.5", sum === 3.5, `got ${sum}`);

function checkTensorAdd(name, tensorAdd, n) {
  const a = Array.from({ length: n }, (_, i) => i + 1);
  const b = Array.from({ length: n }, (_, i) => 10 * (i + 1) + 0.5);
  const aOffset = 0;
  const bOffset = aOffset + n * BYTES_PER_FLOAT;
  const outOffset = bOffset + n * BYTES_PER_FLOAT;

  const floats = new Float32Array(memory.buffer);
  floats.set(a, aOffset / BYTES_PER_FLOAT);
  floats.set(b, bOffset / BYTES_PER_FLOAT);
  // NaN shows elements that were never written; the extra slot after out catches writing past the end.
  const out = new Float32Array(memory.buffer, outOffset, n + 1);
  out.fill(NaN);

  tensorAdd(aOffset, bOffset, outOffset, n);

  const expected = a.map((value, i) => Math.fround(value + b[i]));
  const actual = Array.from(out.subarray(0, n));
  check(
    `${name}, n = ${n}`,
    actual.every((value, i) => value === expected[i]) && Number.isNaN(out[n]),
    `expected [${expected}], got [${actual}], out[${n}] = ${out[n]} (must stay NaN)`,
  );
}

// For a SIMD version (4 floats per step): 0 = empty, 3 = only the tail,
// 5 = one SIMD step plus a tail of 1, 8 = SIMD steps only, 11 = both.
const sizes = [0, 3, 5, 8, 11];
for (const name of ["tensor_add", "tensor_add_simd"]) {
  const tensorAdd = instance.exports[name];
  if (typeof tensorAdd !== "function") {
    console.log(`SKIP  ${name} is not exported`);
    continue;
  }
  for (const n of sizes) checkTensorAdd(name, tensorAdd, n);
}

process.exit(failures === 0 ? 0 : 1);
