// 画面の確認：モデルを動かさずに、記録したサイドカーのイベント（tools/ws_client.py --events-out）を流して PNG を撮る。
//   npm run shot -- <events.jsonl> <out.png> [--upto N] [--theme light|dark] [--size 1180x780] [--overlay]
// --upto N：先頭の N 件だけ流す（話している途中の画面を撮る）。--open：ダイアログやメニューを開いて撮る
import { spawnSync } from 'node:child_process'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import electron from 'electron'

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    upto: { type: 'string' },
    theme: { type: 'string' },
    size: { type: 'string' },
    overlay: { type: 'boolean' },
    settings: { type: 'string' }, // アプリの設定（JSON）を上書きする。例 '{"swapLanes":true,"textSize":30}'
    open: { type: 'string' }, // 開いて撮る：settings / models / glossary / menu / status。recording は録音中の見た目
  },
})
const [events, out] = positionals
if (!events || !out) {
  console.error('usage: npm run shot -- <events.jsonl> <out.png> [--upto N] [--theme light|dark] [--size WxH] [--overlay] [--open settings|models|glossary|menu|status]')
  process.exit(2)
}
const userData = mkdtempSync(join(tmpdir(), 'jaen-live-shot-'))
const env = {
  ...process.env,
  JAEN_LIVE_SHOT_EVENTS: resolve(events),
  JAEN_LIVE_SHOT_OUT: resolve(out),
  JAEN_LIVE_SHOT_UPTO: values.upto ?? '',
  JAEN_LIVE_SHOT_THEME: values.theme ?? '',
  JAEN_LIVE_SHOT_SIZE: values.size ?? '1180x780',
  JAEN_LIVE_SHOT_OVERLAY: values.overlay ? '1' : '',
  JAEN_LIVE_SHOT_SETTINGS: values.settings ?? '',
  JAEN_LIVE_SHOT_OPEN: values.open ?? '',
}
const result = spawnSync(electron, ['.', `--user-data-dir=${userData}`], { stdio: 'inherit', env })
process.exit(result.status ?? 1)
