// Full-file string scan for a regex, printing the surrounding context.
// usage: node strscan.mjs <file> <regex> [maxHits]
import fs from 'node:fs'

const [file, pat, maxArg] = process.argv.slice(2)
const maxHits = Number(maxArg || 6)
const re = new RegExp(pat, 'gi')
const fd = fs.openSync(file, 'r')
const size = fs.fstatSync(fd).size
const CHUNK = 8 * 1024 * 1024
const OVERLAP = 512
let hits = 0
let tail = Buffer.alloc(0)
let pos = 0
while (pos < size && hits < maxHits) {
  const len = Math.min(CHUNK, size - pos)
  const buf = Buffer.alloc(len)
  fs.readSync(fd, buf, 0, len, pos)
  const text = Buffer.concat([tail, buf]).toString('latin1')
  let m
  re.lastIndex = 0
  while ((m = re.exec(text)) && hits < maxHits) {
    const ctx = text.slice(Math.max(0, m.index - 220), m.index + 260)
    console.log(`--- hit at file offset ~${pos - tail.length + m.index}`)
    console.log(JSON.stringify(ctx))
    hits++
  }
  tail = text.slice(-OVERLAP) ? Buffer.from(text.slice(-OVERLAP), 'latin1') : Buffer.alloc(0)
  pos += len
}
fs.closeSync(fd)
console.log(`scanned ${size} bytes, hits=${hits}`)
