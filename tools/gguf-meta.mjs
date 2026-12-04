// Minimal GGUF metadata reader: dumps the KV block (no tensor data touched).
import { openSync, readSync, closeSync, fstatSync } from 'node:fs';

const path = process.argv[2];
if (!path) { console.error('usage: node gguf-meta.mjs <file.gguf>'); process.exit(2); }
const fd = openSync(path, 'r');
const size = fstatSync(fd).size;

// Slurp up to 8 MB of header; metadata for these models is well under that.
const cap = Math.min(size, 8 * 1024 * 1024);
const buf = Buffer.alloc(cap);
readSync(fd, buf, 0, cap, 0);
closeSync(fd);

let o = 0;
const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v; };
const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; };
const i32 = () => { const v = buf.readInt32LE(o); o += 4; return v; };
const f32 = () => { const v = buf.readFloatLE(o); o += 4; return v; };
const str = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s; };

const magic = buf.toString('ascii', 0, 4);
o = 4;
const version = u32();
const tensorCount = u64();
const kvCount = u64();
console.log(`magic=${magic} version=${version} tensors=${tensorCount} kv=${kvCount} fileBytes=${size}`);

const TYPE_NAMES = { 0: 'u8', 1: 'i8', 2: 'u16', 3: 'i16', 4: 'u32', 5: 'i32', 6: 'f32', 7: 'bool', 8: 'string', 9: 'array', 10: 'u64', 11: 'i64', 12: 'f64' };

function readValue(t) {
  switch (t) {
    case 0: { const v = buf.readUInt8(o); o += 1; return v; }
    case 1: { const v = buf.readInt8(o); o += 1; return v; }
    case 2: { const v = buf.readUInt16LE(o); o += 2; return v; }
    case 3: { const v = buf.readInt16LE(o); o += 2; return v; }
    case 4: return u32();
    case 5: return i32();
    case 6: return f32();
    case 7: { const v = buf.readUInt8(o) !== 0; o += 1; return v; }
    case 8: return str();
    case 9: {
      const at = u32();
      const n = u64();
      if (n > 4096) { o = buf.length; return `<array len=${n} type=${TYPE_NAMES[at] ?? at} skipped>`; }
      const arr = [];
      for (let i = 0; i < n; i++) arr.push(readValue(at));
      return arr;
    }
    case 10: return u64();
    case 11: { const v = Number(buf.readBigInt64LE(o)); o += 8; return v; }
    case 12: { const v = buf.readDoubleLE(o); o += 8; return v; }
    default:
      o = buf.length;
      return `<unknown type ${t}>`;
  }
}

const interesting = /^(general\.(architecture|name|file_type|quantization_version)|[a-z0-9_]+\.(context_length|block_count|attention\.head_count|attention\.head_count_kv|attention\.key_length|attention\.value_length|embedding_length|expert_count|expert_used_count|rope\.freq_base|rope\.scaling|ssm\.|full_attention_interval|vocab_size))/;

const rows = [];
for (let i = 0; i < kvCount && o < buf.length; i++) {
  const key = str();
  const t = u32();
  const val = readValue(t);
  if (interesting.test(key) || /\.(head_count|context_length|block_count)$/.test(key)) rows.push([key, TYPE_NAMES[t] ?? t, val]);
}
for (const [k, t, v] of rows) {
  const shown = Array.isArray(v) ? `[${v.slice(0, 8).join(', ')}${v.length > 8 ? ', …' : ''}] (len ${v.length})` : v;
  console.log(`${k} = ${shown}   <${t}>`);
}
if (o >= buf.length) console.log('WARN: header grew past the 8 MB slurp window');
