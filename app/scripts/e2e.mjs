// 通しのテスト：アプリを起動して WAV を実時間で流し、確定テキストを JSONL に書き出して終わる。
//   npm run e2e -- <WAV> <出力.jsonl> [サイドカーの引数...]
// ターミナル版の `jaen-live --input <WAV> --settled-out <出力>` と同じ確定テキストになるかを比べる用。
// 環境変数 JAEN_LIVE_E2E_SOURCE=mic / system で、マイクとシステム音声の経路を疑似的に通す（src/main/e2e.ts）。
// JAEN_LIVE_E2E_APP にインストールしたアプリの実行ファイルを指すと、開発中の electron の代わりにそれを起動する。
import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import electron from 'electron'

const [wav, out, ...serverArgs] = process.argv.slice(2)
if (!wav || !out) {
  console.error('usage: npm run e2e -- <WAV> <out.jsonl> [server args...]')
  process.exit(2)
}
// 普段の設定（userData）を汚さないように、別のフォルダで動かす
const userData = mkdtempSync(join(tmpdir(), 'jaen-live-e2e-'))
const env = {
  ...process.env,
  JAEN_LIVE_E2E_WAV: resolve(wav),
  JAEN_LIVE_E2E_OUT: resolve(out),
  JAEN_LIVE_E2E_ARGS: JSON.stringify(serverArgs),
  JAEN_LIVE_E2E_SHOT: resolve(out).replace(/\.jsonl$/, ''),
}
const installed = process.env.JAEN_LIVE_E2E_APP
const result = installed
  ? spawnSync(installed, [`--user-data-dir=${userData}`], { stdio: 'inherit', env })
  : spawnSync(electron, ['.', `--user-data-dir=${userData}`], { stdio: 'inherit', env })
// 確定が1つもなければ失敗にする（音が届かない・声として拾えないときも、アプリは flushed まで進んで正常に終わる）
const settled = existsSync(resolve(out)) ? readFileSync(resolve(out), 'utf8').split('\n').filter(Boolean).length : 0
if (result.status === 0 && settled === 0) console.error('e2e: 確定が1つもありません')
process.exit(result.status === 0 && settled === 0 ? 1 : (result.status ?? 1))
