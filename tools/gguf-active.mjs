// 缁熻 GGUF 閲屾瘡绫诲紶閲忕殑瀛楄妭鏁帮紝浼扮畻 Qwen4 杩欑被 MoE 鐨勩€屾瘡 token 瀹為檯瑕佽澶氬皯鏉冮噸銆嶃€?// 鍙鏂囦欢鍓嶆锛堝惈 metadata + tensor info锛夛紝涓嶈鏉冮噸鏁版嵁銆?// 鐢ㄦ硶: node tools\gguf-active.mjs <model.gguf> [nExpertUsed] [nExpertTotal]
import { openSync, readSync, closeSync, statSync } from 'node:fs'

const path = process.argv[2]
const nUsed = Number(process.argv[3] ?? 8)
const nTotal = Number(process.argv[4] ?? 256)
if (!path) { console.error('usage: node gguf-active.mjs <model.gguf> [nUsed] [nTotal]'); process.exit(2) }

const fileSize = statSync(path).size
const cap = Math.min(fileSize, 192 * 1024 * 1024)
const buf = Buffer.alloc(cap)
const fd = openSync(path, 'r')
readSync(fd, buf, 0, cap, 0)
closeSync(fd)

let o = 0
const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v }
const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v }
const strRaw = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s }
const skipStr = () => { const n = u64(); o += n }

function skipValue(t) {
  switch (t) {
    case 0: case 1: case 7: o += 1; break
    case 2: case 3: o += 2; break
    case 4: case 5: case 6: o += 4; break
    case 8: skipStr(); break
    case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skipValue(et); break }
    case 10: case 11: case 12: o += 8; break
    default: throw new Error('unknown gguf value type ' + t + ' at ' + o)
  }
}
function readScalar(t) {
  switch (t) {
    case 0: { const v = buf.readUInt8(o); o += 1; return v }
    case 1: { const v = buf.readInt8(o); o += 1; return v }
    case 2: { const v = buf.readUInt16LE(o); o += 2; return v }
    case 4: { const v = buf.readUInt32LE(o); o += 4; return v }
    case 5: { const v = buf.readInt32LE(o); o += 4; return v }
    case 10: { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v }
    default: skipValue(t); return undefined
  }
}

if (buf.toString('ascii', 0, 4) !== 'GGUF') throw new Error('not a gguf')
o = 4
const version = u32()
const tensorCount = u64()
const kvCount = u64()

const meta = {}
for (let i = 0; i < kvCount; i++) {
  const key = strRaw()
  const t = u32()
  if (/context_length|block_count|expert_count|expert_used_count|file_type|architecture|head_count$|embedding_length|full_attention_interval/.test(key)) {
    const v = readScalar(t)
    if (v !== undefined) meta[key] = v
  } else {
    skipValue(t)
  }
}

const tensors = []
for (let i = 0; i < tensorCount; i++) {
  const name = strRaw()
  const nDims = u32()
  const dims = []
  for (let d = 0; d < nDims; d++) dims.push(u64())
  const type = u32()
  u64()
  tensors.push({ name, dims, type })
}

// ggml type -> [elems_per_block, bytes_per_block]
const BLK = {
  0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 20], 7: [32, 22], 8: [32, 34], 9: [32, 36],
  10: [256, 84], 11: [256, 110], 12: [256, 144], 13: [256, 176], 14: [256, 210], 15: [256, 292],
  16: [256, 66], 17: [256, 74], 18: [256, 98], 19: [256, 50], 20: [32, 18], 21: [256, 110], 22: [256, 82],
  23: [256, 136], 24: [1, 1], 25: [1, 2], 26: [1, 4], 27: [1, 8], 28: [1, 8], 29: [256, 56], 30: [1, 2],
  34: [256, 66], 35: [256, 74],
}
const TNAME = { 2: 'Q4_0', 8: 'Q8_0', 12: 'Q4_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 30: 'BF16', 1: 'F16', 0: 'F32' }
const tBytes = t => {
  const elems = t.dims.reduce((a, b) => a * b, 1)
  const [nb, bb] = BLK[t.type] ?? [1, 4]
  return (elems / nb) * bb
}

const groups = new Map()
const typeBytes = new Map()
let total = 0
for (const t of tensors) {
  const b = tBytes(t)
  total += b
  typeBytes.set(t.type, (typeBytes.get(t.type) ?? 0) + b)
  const kind = /_exps\.|experts?\./i.test(t.name) ? 'moe-expert'
    : /per_layer|engram|ple/i.test(t.name) ? 'engram/ple'
      : /attn_/.test(t.name) ? 'attention'
        : /ffn_/.test(t.name) ? 'ffn-dense'
          : /token_embd|output\.weight/.test(t.name) ? 'embed/head'
            : 'other'
  groups.set(kind, (groups.get(kind) ?? 0) + b)
}

const GB = x => (x / 1024 ** 3).toFixed(2)
console.log(`file=${path}`)
console.log(`  size=${GB(fileSize)}GiB tensors=${tensorCount} kv=${kvCount} gguf=v${version}`)
console.log(`  arch=${meta['general.architecture']} blocks=${meta['qwen35moe.block_count'] ?? meta['qwen35.block_count']} experts=${meta['qwen35moe.expert_count']} used=${meta['qwen35moe.expert_used_count']} file_type=${meta['general.file_type']}`)
for (const [k, v] of [...groups].sort((a, b) => b[1] - a[1])) console.log(`  ${k.padEnd(12)} ${GB(v).padStart(7)} GiB  ${((v / total) * 100).toFixed(1)}%`)
console.log(`  types: ${[...typeBytes].sort((a, b) => b[1] - a[1]).map(([t, b]) => `${TNAME[t] ?? t}=${GB(b)}`).join(' ')}`)
const exps = groups.get('moe-expert') ?? 0
const active = total - exps + exps * (nUsed / nTotal)
console.log(`  total=${GB(total)} GiB  active/token 鈮?${GB(active)} GiB  (${nUsed}/${nTotal} experts)`)
console.log(`  鈫?60 t/s 闇€瑕佸甫瀹?${(active * 60 / 1024).toFixed(0)} GiB/s = ${(active * 60 / 1024 * 1024).toFixed(0)} GB/s`)

