// Minimal GGUF tensor-name lister: parses the KV block, then the tensor infos.
// usage: node gguf-names.mjs <file.gguf> [regex] [limit]
import { openSync, readSync, closeSync, fstatSync } from 'node:fs';

const path = process.argv[2];
if (!path) { console.error('usage: node gguf-names.mjs <file.gguf> [regex] [limit]'); process.exit(2); }
const filter = process.argv[3] ? new RegExp(process.argv[3], 'i') : /.*/;
const limit = Number(process.argv[4] ?? 40);

const fd = openSync(path, 'r');
const size = fstatSync(fd).size;
const cap = Math.min(size, 32 * 1024 * 1024);
const buf = Buffer.alloc(cap);
readSync(fd, buf, 0, cap, 0);
closeSync(fd);

let o = 0;
const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v; };
const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; };
const str = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s; };

o = 4;
const version = u32();
const tensorCount = u64();
const kvCount = u64();

function skipValue(t) {
  switch (t) {
    case 0: case 1: case 7: o += 1; return;
    case 2: case 3: o += 2; return;
    case 4: case 5: case 6: o += 4; return;
    case 8: { const n = u64(); o += n; return; }
    case 9: { const at = u32(); const n = u64(); for (let i = 0; i < n; i++) skipValue(at); return; }
    case 10: case 11: case 12: o += 8; return;
    default: throw new Error(`unknown kv type ${t}`);
  }
}

for (let i = 0; i < kvCount; i++) { str(); skipValue(u32()); }

const TYPE = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
  10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K',
  16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S',
  22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
  29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0',
};
let shown = 0;
const hits = [];
for (let i = 0; i < tensorCount; i++) {
  const name = str();
  const nDims = u32();
  const dims = [];
  for (let d = 0; d < nDims; d++) dims.push(u64());
  const type = u32();
  const offset = u64();
  if (filter.test(name)) {
    hits.push(`${name.padEnd(52)} ${(TYPE[type] ?? type).padEnd(8)} [${dims.join(' x ')}] off=${offset}`);
  }
}
console.log(`file=${path}\ntensors=${tensorCount} matched=${hits.length}`);
for (const h of hits.slice(0, limit)) console.log('  ' + h);
