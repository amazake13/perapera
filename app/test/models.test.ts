import { createHash, randomBytes } from 'node:crypto'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { createServer, Server } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { Downloader, ModelEntry, Progress } from '../src/main/models'

const body = randomBytes(300_000)
const sha = createHash('sha256').update(body).digest('hex')
let server: Server
let url = ''
const ranges: (string | undefined)[] = []

beforeAll(async () => {
  server = createServer((req, res) => {
    ranges.push(req.headers.range)
    const match = /^bytes=(\d+)-$/.exec(req.headers.range ?? '')
    if (match) {
      const start = Number(match[1])
      res.writeHead(206, { 'content-length': body.length - start, 'content-range': `bytes ${start}-${body.length - 1}/${body.length}` })
      res.end(body.subarray(start))
    } else {
      res.writeHead(200, { 'content-length': body.length })
      res.end(body)
    }
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
  const address = server.address()
  url = `http://127.0.0.1:${typeof address === 'object' && address ? address.port : 0}/file.bin`
})

afterAll(() => server.close())

function entry(sha256 = sha, withUrl = true): ModelEntry {
  return {
    id: 'm', label: 'm', use: '', license: 'MIT', license_url: '',
    files: [{ path: 'm/file.bin', url: withUrl ? url : undefined, size: body.length, sha256 }],
  }
}

function collect(): [Progress[], Downloader] {
  const events: Progress[] = []
  return [events, new Downloader((p) => events.push(p))]
}

describe('Downloader', () => {
  it('downloads and verifies sha256', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'models-'))
    const [events, downloader] = collect()
    await downloader.download(dir, entry())
    expect(events.at(-1)?.done).toBe(true)
    expect(readFileSync(join(dir, 'm/file.bin')).equals(body)).toBe(true)
  })

  it('resumes from a .part file with a Range request', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'models-'))
    mkdirSync(join(dir, 'm'))
    writeFileSync(join(dir, 'm/file.bin.part'), body.subarray(0, 100_000))
    ranges.length = 0
    const [events, downloader] = collect()
    await downloader.download(dir, entry())
    expect(ranges).toEqual(['bytes=100000-'])
    expect(events.at(-1)?.done).toBe(true)
    expect(readFileSync(join(dir, 'm/file.bin')).equals(body)).toBe(true)
  })

  it('rejects a file whose sha256 does not match', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'models-'))
    const [events, downloader] = collect()
    await downloader.download(dir, entry('0'.repeat(64)))
    expect(events.at(-1)?.error).toMatch(/sha256/)
    expect(existsSync(join(dir, 'm/file.bin'))).toBe(false)
  })

  it('imports from a folder with the same layout', async () => {
    const source = mkdtempSync(join(tmpdir(), 'pack-'))
    mkdirSync(join(source, 'm'))
    writeFileSync(join(source, 'm/file.bin'), body)
    const dir = mkdtempSync(join(tmpdir(), 'models-'))
    const [events, downloader] = collect()
    await downloader.importFrom(dir, entry(sha, false), source)
    expect(events.at(-1)?.done).toBe(true)
    expect(readFileSync(join(dir, 'm/file.bin')).equals(body)).toBe(true)
  })
})
