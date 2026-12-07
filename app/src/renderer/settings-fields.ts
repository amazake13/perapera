// 設定画面に出す項目（configs/default.yaml と同じキー）。変えた項目は {"type": "config", "set": {...}} で
// サイドカーに送り、モデルを読み直す。実装は ONNX だけにしたので、runtime と device は出さない。

export interface Field {
  key: string
  label: string
  options?: (string | number | null)[]
  step?: number
}

export const FIELDS: Field[] = [
  { key: 'lid', label: '言語判定', options: ['none', 'ecapa', 'nemotron_tag'] },
  { key: 'lang', label: '言語（判定なしのとき）', options: ['ja', 'en'] },
  { key: 'asr.ja', label: '日本語の ASR', options: ['haas', 'nemotron'] },
  { key: 'asr.en', label: '英語の ASR', options: ['parakeet', 'nemotron'] },
  { key: 'pending.source', label: '途中結果', options: ['reread', 'nemotron_native', 'none'] },
  { key: 'pending.interval_ms', label: '読み直しの間隔 Δ（ms）', step: 50 },
  { key: 'asr.nemotron.mode', label: 'Nemotron のモード', options: ['reread', 'native'] },
  { key: 'onnx.haas.quantization', label: 'Haas（onnx）の量子化', options: [null, 'int8'] },
  { key: 'onnx.parakeet.quantization', label: 'Parakeet（onnx）の量子化', options: [null, 'int8'] },
  { key: 'segmenter.pause_seconds', label: '区切りの無音（秒）', step: 0.1 },
  { key: 'segmenter.max_phrase_seconds', label: 'フレーズの最大長（秒）', step: 1 },
  { key: 'vad.threshold', label: 'VAD のしきい値', step: 0.05 },
  { key: 'glossary.asr', label: '用語集の使い方（ASR）', options: ['none', 'boost', 'post', 'boost+post'] },
  { key: 'mt.engine', label: '翻訳の動かし方', options: ['llama-server', 'onnx'] },
  { key: 'mt.onnx.model', label: '翻訳（onnx）のモデル', options: ['CAT-Translate-0.8b-onnx-int4', 'CAT-Translate-1.4b-onnx-int4', 'CAT-Translate-3.3b-onnx-int4'] },
  { key: 'mt.context_sentences', label: '翻訳の文脈（文数。llama-server のとき）', step: 1 },
]

export function getPath(config: Record<string, unknown>, key: string): unknown {
  return key.split('.').reduce<unknown>((node, part) => (node as Record<string, unknown> | undefined)?.[part], config)
}

// よく使う組み合わせ。選ぶと、ここにある項目だけをまとめて変える（ほかの項目はそのまま）
export interface Preset {
  label: string
  detail: string
  values: Record<string, string>
}

export const PRESETS: Preset[] = [
  {
    label: '正確さを優先',
    detail: '日本語は Haas、英語は Parakeet。話している途中の文字は、読み直すたびに少し変わります',
    values: { lid: 'ecapa', 'asr.ja': 'haas', 'asr.en': 'parakeet', 'pending.source': 'reread' },
  },
  {
    label: '書き換わらない文字',
    detail: '日英とも Nemotron で、出た文字は変わりません。軽くて速いですが、誤りはやや多めです',
    values: { lid: 'ecapa', 'asr.ja': 'nemotron', 'asr.en': 'nemotron', 'asr.nemotron.mode': 'native', 'pending.source': 'nemotron_native' },
  },
]

// 動かない組み合わせなら、その理由を返す（Python の core/app.py の check_config と同じ条件）
export function comboError(get: (key: string) => unknown): string | null {
  if (get('pending.source') !== 'nemotron_native') return null
  const lid = get('lid')
  const models = lid === 'nemotron_tag' ? ['nemotron'] : lid === 'ecapa' ? [get('asr.ja'), get('asr.en')] : [get(`asr.${get('lang')}`)]
  if (models.every((m) => m === 'nemotron') && get('asr.nemotron.mode') === 'native') return null
  return (
    '途中結果の nemotron_native は、ASR を Nemotron にし、Nemotron のモードを native にしたときだけ使えます' +
    '（言語判定が ecapa のときは日本語と英語の両方を Nemotron に）。上の組み合わせから選べます'
  )
}
