"""言語判定：speechbrain/lang-id-voxlingua107-ecapa（Apache-2.0）。

107 言語の出力から ja と en の2つだけを取り出し、大きいほうを選ぶ（ステップ5の仕様）。
モデルは hyperparams.yaml と同じ値で部品を直接組み、重みを読む（from_hparams は YAML を実行し、
ネットから取りに行くことがあるので使わない）。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/ecapa/lang-id-voxlingua107-ecapa"


class EcapaLID:
    def __init__(self, model: str | Path = DEFAULT_MODEL, device: str = "cpu",
                 languages: tuple[str, ...] = ("ja", "en")):
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.lobes.models.Xvector import Classifier
        from speechbrain.processing.features import InputNormalization

        model = Path(model)
        self.device = torch.device(device)
        self.features = Fbank(n_mels=60, left_frames=0, right_frames=0, deltas=False)
        self.norm = InputNormalization(norm_type="sentence", std_norm=False)
        self.embedding = ECAPA_TDNN(input_size=60, channels=[1024, 1024, 1024, 1024, 3072],
                                    kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                                    attention_channels=128, lin_neurons=256)
        self.classifier = Classifier(input_shape=[None, None, 256], activation=torch.nn.LeakyReLU,
                                     lin_blocks=1, lin_neurons=512, out_neurons=107)
        for part, name in ((self.embedding, "embedding_model.ckpt"), (self.classifier, "classifier.ckpt")):
            part.load_state_dict(torch.load(model / name, map_location="cpu", weights_only=True))
            part.to(self.device).eval()
        labels = {}
        for line in (model / "label_encoder.txt").read_text(encoding="utf-8").splitlines():
            if "=>" in line and line.startswith("'"):
                label, index = line.rsplit("=>", 1)
                labels[label.strip().strip("'").split(":")[0]] = int(index)
        self.languages = languages
        self.indices = [labels[lang] for lang in languages]

    @torch.inference_mode()
    def scores(self, audio: np.ndarray) -> dict[str, float]:
        """各言語の対数事後確率（107 言語の中での値）。"""
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(self.device)
        lens = torch.ones(1, device=self.device)
        feats = self.norm(self.features(wav), lens)
        logp = self.classifier(self.embedding(feats, lens)).squeeze()
        return {lang: float(logp[i]) for lang, i in zip(self.languages, self.indices)}

    def __call__(self, audio: np.ndarray) -> tuple[str, dict]:
        started = time.perf_counter()
        scores = self.scores(audio)
        lang = max(scores, key=scores.get)
        return lang, {"scores": scores, "seconds": time.perf_counter() - started}
