"""設定からコア一式（VAD・区切り・ASR・ワーカー・パイプライン）を組み立てる。
ターミナル版も WebSocket サーバー（ステップ10）も、これを使う。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from jaen_live.asr.base import ASRBackend, create
from jaen_live.audio.segmenter import PhraseSegmenter, SegmenterConfig
from jaen_live.audio.vad import RmsGate, SileroVAD, SpeechGate
from jaen_live.config import resolve_device
from jaen_live.core.pipeline import Pipeline, Sink
from jaen_live.core.worker import InferenceWorker
from jaen_live.glossary.glossary import Glossary
from jaen_live.glossary.hook import GlossaryHook


def make_gate(config: dict):
    vad = config["vad"]
    if vad["kind"] == "rms":
        return RmsGate(vad["silence_rms"])
    return SpeechGate(SileroVAD(vad["model"]), vad["threshold"], vad.get("neg_threshold"))


def backend_options(config: dict, model: str) -> dict:
    runtime = config["runtime"]
    if runtime == "nemo" and model in ("haas", "parakeet"):
        # asr.<model> の項目（model、encoder_dtype、decoder_device など）はそのままクラスに渡す
        return {**config["asr"][model], "device": resolve_device(config["device"])}
    if runtime == "nemo" and model == "nemotron":
        return {**config["asr"]["nemotron"], "device": resolve_device(config["device"])}
    if runtime == "onnx":
        onnx = config["onnx"]
        options = {**onnx[model], "device": resolve_device(config["device"], "onnx"), "threads": onnx["threads"]}
        if model == "nemotron":  # モードと言語の指定は nemo と共通（model は ONNX のフォルダ）
            nemotron = config["asr"]["nemotron"]
            options.update(mode=nemotron["mode"], chunk_ms=nemotron["chunk_ms"], language=nemotron["language"])
        return options
    raise ValueError(f"no options for {runtime}/{model}")


def make_glossary(config: dict, glossary: Glossary | None = None) -> GlossaryHook | None:
    """glossary を渡さなければ glossary.path のファイルから読む。"""
    g = config["glossary"]
    if glossary is None:
        if not g.get("path"):
            return None
        glossary = Glossary.load(g["path"])
    return GlossaryHook(glossary, g["asr"], bool(g["pending"]))


def make_lid(config: dict):
    if config["lid"] == "ecapa":
        e = config["ecapa"]
        if config["runtime"] == "onnx":
            from jaen_live.lid.ecapa_onnx import EcapaOnnxLID

            return EcapaOnnxLID(e["onnx_model"], threads=config["onnx"]["threads"])
        from jaen_live.lid.ecapa import EcapaLID

        return EcapaLID(e["model"], e["device"])
    return None


def onnx_mt_path(config: dict) -> Path:
    """mt.onnx.model がフォルダの名前だけなら、モデルのフォルダの cat-translate/ の下とみなす（アプリの設定画面から
    置き場所を気にせずに選べるように）。"""
    path = Path(config["mt"]["onnx"]["model"])
    if not path.is_absolute() and len(path.parts) == 1:
        return Path(config["models_dir"]) / "cat-translate" / path
    return path


def make_translator(config: dict, sinks: list[Sink]):
    """（Translator, start / stop を持つもの か None）。翻訳のモデルはまだ読まない（ASR を読み込み終えてから
    start する。読み込み中のメモリの山と重ねないため。docs/step5_report.md）。
    engine が llama-server なら LlamaServer（url を指定したときは None）、onnx なら GenaiClient。"""
    from jaen_live.mt.prompts import build_cat_prompt, build_prompt
    from jaen_live.mt.translator import Translator

    mt = config["mt"]
    if mt["engine"] == "onnx":
        from jaen_live.mt.onnx_genai import GenaiClient

        o = mt["onnx"]
        client = server = GenaiClient(onnx_mt_path(config), mt["max_tokens"], o["device"], o["threads"])
        prompt = build_cat_prompt
    else:
        from jaen_live.mt.llama_server import LlamaClient, LlamaServer

        server = None if mt["url"] else LlamaServer(**mt["server"])
        client = LlamaClient(mt["url"] or server.url, mt["sampling"], mt["max_tokens"])
        prompt = build_prompt
    glossary = Glossary.load(config["glossary"]["path"]) if config["glossary"].get("path") else None
    translator = Translator(client, sinks, glossary, mt["context_sentences"], mt["hold_seconds"],
                            mt["hold_cut_seconds"], prompt=prompt)
    return translator, server


def languages(config: dict) -> list[str]:
    return ["ja", "en"] if config["lid"] != "none" else [config["lang"]]


@dataclass
class Core:
    config: dict
    worker: InferenceWorker
    asr: dict[str, ASRBackend]
    pipeline: Pipeline
    sinks: list[Sink] = field(default_factory=list)
    loaded: dict = field(default_factory=dict)

    def close(self) -> None:
        for backend in self.loaded.values():
            self.worker.call(backend.close)
        self.worker.close()


def check_config(config: dict) -> None:
    """モデルを読む前に、組み合わせを確かめる（読み込んだあとや、音声が来てから気づくのを避ける）。"""
    if config["pending"]["source"] == "nemotron_native":
        # Pipeline._native_backend と同じ条件：ストリームを流すモデルが native の Nemotron であること
        if config["lid"] == "nemotron_tag":
            models = {"nemotron"}
        elif config["lid"] == "ecapa":
            models = {config["asr"]["ja"], config["asr"]["en"]}
        else:
            models = {config["asr"][config["lang"]]}
        if models != {"nemotron"} or config["asr"]["nemotron"]["mode"] != "native":
            raise ValueError("途中結果の nemotron_native は、ASR を Nemotron にし、Nemotron のモードを native に"
                             "したときだけ使えます（言語判定が ecapa のときは日本語と英語の両方を Nemotron に）。"
                             "確定も Nemotron が出します")


def build(config: dict, sinks: list[Sink]) -> Core:
    check_config(config)
    worker = InferenceWorker()
    asr: dict[str, ASRBackend] = {}
    loaded: dict[str, ASRBackend] = {}  # 同じモデルを2言語や言語判定で使うときは1つだけ読む

    def load(model: str) -> ASRBackend:
        if model not in loaded:
            options = backend_options(config, model)
            loaded[model] = worker.call(lambda: create(config["runtime"], model, **options))
            worker.call(loaded[model].warm_up)
        return loaded[model]

    for lang in languages(config):
        asr[lang] = load(config["asr"][lang])
    tagger = load("nemotron") if config["lid"] == "nemotron_tag" else None
    lid = worker.call(lambda: make_lid(config))
    segmenter = PhraseSegmenter(make_gate(config), SegmenterConfig(**config["segmenter"]))
    pipeline = Pipeline(segmenter, asr, worker, sinks, lang=config["lang"],
                        pending_source=config["pending"]["source"],
                        interval=config["pending"]["interval_ms"] / 1000,
                        glossary=make_glossary(config), lid=lid, lid_mode=config["lid"],
                        lid_seconds=config["lid_seconds"], tagger=tagger)
    return Core(config, worker, asr, pipeline, sinks, loaded=loaded)
