// Probe whether the XeStrata engine can serve a GGUF or a built pack.
// usage (native gguf): node strata-probe.mjs <exe> <shard1> <shard2> [maxContext] [extra args...]
// usage (pack):        node strata-probe.mjs --pack <exe> <packDir> [maxContext] [extra args...]
import { spawn } from 'node:child_process'

const packMode = process.argv[2] === '--pack'
let exe, s1, s2, ctxArg, extra
if (packMode) {
  exe = process.argv[3]; s1 = null; s2 = null
  const packDir = process.argv[4]
  ctxArg = process.argv[5]
  extra = ['--pack', packDir, ...process.argv.slice(6)]
} else {
  ;[exe, s1, s2, ctxArg, ...extra] = process.argv.slice(2)
}
const ctx = ctxArg || '8192'
const args = ['--serve']
if (!packMode && s1) args.push('--native', s1)
if (!packMode && s2) args.push('--ple-gguf', s2)
args.push('--max-context', ctx, '--kv', 'q4_0', ...extra)

console.log('[probe] ' + exe + ' ' + args.join(' '))
const p = spawn(exe, args, {
  cwd: process.env.LOCALAPPDATA + '\\xestrata\\state',
  env: { ...process.env, PATH: 'D:\\aimodels\\xestrata\\app\\XeStrata-0.2.2-1-windows-x64\\app\\python\\Library\\bin;D:\\aimodels\\xestrata\\app\\XeStrata-0.2.2-1-windows-x64\\app\\engine;' + process.env.PATH },
  stdio: ['pipe', 'pipe', 'pipe'],
})

let ready = false
const t0 = Date.now()
const stamp = () => ((Date.now() - t0) / 1000).toFixed(1) + 's'

let buf = ''
p.stdout.setEncoding('utf8')
p.stdout.on('data', (chunk) => {
  buf += chunk
  let i
  while ((i = buf.indexOf('\n')) >= 0) {
    const line = buf.slice(0, i)
    buf = buf.slice(i + 1)
    console.log(`[out ${stamp()}] ${line.slice(0, 300)}`)
    if (/^READY/.test(line)) {
      ready = true
      console.log('[probe] engine reported READY')
      // reserve VRAM then ask for a tiny generation with token ids 278,9707
      p.stdin.write('VRAM 700\n')
      setTimeout(() => {
        console.log('[probe] sending GEN 8 ...')
        p.stdin.write('GEN 8 278,9707,11,220,18\n')
      }, 500)
    }
    if (/^DONE/.test(line)) {
      console.log('[probe] got DONE, quitting')
      p.stdin.write('QUIT\n')
    }
  }
})
p.stderr.setEncoding('utf8')
p.stderr.on('data', (c) => {
  for (const line of String(c).split('\n')) if (line.trim()) console.log(`[err ${stamp()}] ${line.slice(0, 300)}`)
})
p.on('exit', (code, sig) => {
  console.log(`[probe] exit code=${code} sig=${sig} ready=${ready} after ${stamp()}`)
  process.exit(0)
})

setTimeout(() => {
  console.log(`[probe] timeout after ${stamp()} ready=${ready}; killing`)
  try { p.stdin.write('QUIT\n') } catch {}
  setTimeout(() => { try { p.kill() } catch {}; process.exit(1) }, 3000)
}, 240000)
