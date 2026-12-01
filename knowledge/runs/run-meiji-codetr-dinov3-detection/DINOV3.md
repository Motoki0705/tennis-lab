# DINOv3 ViT-7B/16 + Plain-DETR

[#2702](https://github.com/Motoki0705/tennis-lab/issues/2702) の `dinov3_vit7b16_de` 条件。論文の COCO val2017 box AP は短辺 2048 の単一スケールで 65.6、TTA で 66.1。Meiji の指標は GVHMR 由来の疑似BBoxに対する選手Recall。未注釈人物がいるため Precision/AP は N/A。 [DINOv3 Table 10・Appendix D.9](https://arxiv.org/html/2508.10104v1) · [既存比較](../run-meiji-player-model-comparison/README.md)

| 主条件 | 計測状態 | 根拠 |
| --- | --- | --- |
| PT16、短辺 2048、B=1 | 未計測。現行 GPU の容量を超過 | 公式重みは到着待ち。Eager のFP16テンソル下限 17.30 GiB に対し、RTX 5060 Ti の実容量は 16,311 MiB、probe の上限は 14 GiB。GPU forward を投入せず、この下限を根拠に判定した。 |
| TRT16、短辺 2048、B=1 | 未計測。engine と parity の証拠なし | 小型の公式構造を使う CPU export で legacy exporter が antialias resize を拒否した。7B の export、engine build、PT16 と照合できる GPU は未検証。 |

## 公式資産と利用条件

公式ソースを `6876159a11b4df116f30f667f8c9888617df0751` に固定した。公開 checkout から `dinov3_vit7b16_de(pretrained=False)` を meta device で構成し、hub と同じ backbone、`DetectionHeadConfig`、`build_model`、`PostProcess` を使う。外部ロードは申請フォームで入手したローカルの2ファイルを指定する。 [固定hubとconfig](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/detectors.py) · [配布案内](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/README.md#pretrained-heads---detector-trained-on-coco2017-dataset) · [Metaの申請先](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)

| 資産 | 公式ファイル名 | 公開 SHA-256 接頭辞 | パラメータ数 | FP32テンソルの推定バイト数 |
| --- | --- | --- | ---: | ---: |
| ViT-7B/16 backbone | `dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth` | `a955f4ea` | 6,716,043,264 | 26,864,173,184 |
| Plain-DETR head | `dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth` | `b0235ff7` | 129,070,745 | 516,282,980 |
| 合計 | 2 checkpoint | 完全SHA-256は受領後に固定 | 6,845,114,009 | 27,380,456,164 |

テーブルのバイト数は meta 上で数えた一意のテンソルを FP32 と仮定した値。checkpoint の実ファイルサイズ、保存dtype、完全SHA-256は未確認。head には入力射影 25,168,128、encoder 33,083,904、decoder と共有分類・回帰head 56,116,121、query embedding 2,304,000、proposal など残り 12,398,592 が含まれる。backbone の RoPE buffer 32要素はパラメータ数から除き、テンソル容量に加えた。backbone の事前学習は LVD-1689M。head は backbone を凍結して Objects365 で事前学習し、COCO train2017 で学習した。 [backboneの公式構成](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/backbones.py) · [DINOv3 Appendix D.9](https://arxiv.org/html/2508.10104v1#A4.SS9)

| 用途 | DINOv3 License（2025-08-19）の確認 |
| --- | --- |
| 内部評価 | §1(a) の利用許諾に含まれる。正式配布へのアクセスとライセンシーによる条項受諾が前提。研究成果を出版する場合は §1(b)(ii) に従い DINO Materials の使用を明記する。 |
| 本番利用 | §1(a) に研究目的限定の記載はない。§1(b)(iii)–(v) の法令・プライバシー・貿易管理・用途制限が適用される。今回の本番採用と配布フォームで受領者に提示された条件は未確認。 |
| 再配布 | §1(b)(i) は DINO Materials とその派生物を同契約条件で配布し、契約の写しを添付するよう求める。重み・engine の再配布は別途確認。今回の公開対象は再現コード、条件、ハッシュ、検証記録。 |

[固定版の DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)

## 推論と採点

- ネイティブ HWC BGR uint8 を RGB に変換。D.9 の規則で縦横比を保って短辺を 2048 に揃え、各辺を次の 16 の倍数に切り上げる。公開規則に長辺上限の指定はなく、1920×1080 の画像は幅 3648、高さ 2048。補間は Plain-DETR の実装に合わせ PIL bilinear、`[0,1]` 化後の平均と標準偏差は ImageNet RGB `(0.485, 0.456, 0.406)` と `(0.229, 0.224, 0.225)`。Metaの detector hub は正規化済みCHWのリストを受け取り、前処理の実装を公開hub内に持たない。 [DINOv3 Appendix D.9](https://arxiv.org/html/2508.10104v1#A4.SS9) · [Plain-DETR COCO transform](https://github.com/impiga/Plain-DETR/blob/main/datasets/coco.py) · [Plain-DETR resize](https://github.com/impiga/Plain-DETR/blob/main/datasets/transforms.py)
- `n_windows_sqrt=3` の9窓を順に backbone へ通す。全体画像も左上窓と同じサイズにリサイズして1回通す。各窓で第10/20/30/40層のパッチ特徴を連結し、窓の特徴を元の配置に戻す。全体の低解像度特徴を補間し、窓特徴と連結して32,768chから768chに射影する。backboneのattentionは窓ごとのトークン数の二乗和、6層のhead encoderは画像全体のトークン数の二乗。 [固定版の窓実装](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/detection/models/windows.py) · [DINOv3 Appendix D.9](https://arxiv.org/html/2508.10104v1#A4.SS9)
- hub の eval 設定そのままに `num_queries=two_stage_num_proposals=num_queries_one2one=1500`。91スロットは生のCOCO category IDで person は `1`。`PostProcess(topk=1500, reparam=True)` はスコアを sigmoid に通し、query×class 全体で上位1,500行を取る。絶対座標の `cxcywh` を `xyxy` に変換してリサイズ後の端でclipし、元画像のH/Wへの倍率を各軸に適用する。person 行のスコアは全て保持し、正の面積のboxを保存する。共通 score ≥0.50 などのRecall、小人物Recall、IoU分布、clip/camera別集計は既存 scorer を使う。TTA、NMS、追加の推論score閾値は無効。 [固定版の後処理](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/detection/models/detr.py) · [Plain-DETR のCOCO category ID](https://github.com/impiga/Plain-DETR/blob/main/datasets/coco.py) · [既存 scorer](../../../src/tennis_scene/evaluation/player_pose/README.md)
- 公開の検出hubと D.9 から COCO AP の評価dtypeは確定できない。`layernormbf16` は `eps=1e-5` の名前で、dtype 指定とは別に定義されている。Metaの7Bセグメンテーション・深度の例では BF16 autocast を指定している。PT16 では CUDA FP16 autocast、FP16 の重み、FP32 の RoPE periods と後処理を使用する。FP16 の最大有限値 65,504、BF16 より狭い指数範囲、絶対座標の回帰とRPE、attention 前の投影のため、有限な重みからの推論にも overflow の余地がある。adapterはロード時の変換後重みと各画像の復号前 logits/box を検査する。公式重みでの数値成立性は未確認。比較可能なGPUが確保された場合は、小規模のFP32対照と既存の `compare_detections` で検出の欠測・過剰行・IoU・score差を確認する。BF16 は同じ2バイトの別条件。 [MetaのREADME](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/README.md) · [LayerNorm定義](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/models/vision_transformer.py) · [共通parity契約](../../../src/utils/inference_benchmark.md#出力のparity)
- `Assets.verify()` はソースのHEAD・作業差分、2ファイルの名前・公開接頭辞・完全SHA-256を検査する。`torch.load(mmap=True, weights_only=True, map_location="cpu")` でZIP checkpointを開き、meta 構築したモデルはCUDAに直接FP16で確保する。backbone と `head["model"]` を別々のキー集合に対して検査し、共有する分類・回帰headは同じテンソルへの別名だけ許容する。未知のキー、欠損、同じテンソルに対する異なる値、shape不整合はエラーになる。tensorごとにCPU上でcastしてCUDAへコピーする。host上限は実機 `free -h` で 39 GiB。CPUにFP32モデル全体を展開する方式は使用対象外。 [PyTorch mmap の契約](https://docs.pytorch.org/docs/stable/generated/torch.load.html)

## 計算・メモリ・時間の見積もり

2048×3648の入力は128×228=29,184パッチ。高さの窓分割は43/43/42、幅は76/76/76 パッチ。CLS+register 5個を含め、入力トークン集合は3,273個の系列7本と3,197個の系列3本。積和を2 FLOPsとして、40層の backbone で `2×40×(4D²+3DF)×ΣN + 4×40×D×ΣN²`（`D=4096, F=8192`）にpatch射影を加えると 505.68 TFLOPs。head は入力射影 1.47 TFLOPs、6層の全画像 encoder 17.63 TFLOPs、6層の decoder と proposal 射影など約1.98 TFLOPs。合計は約 **527 TFLOPs/画像**。正規化・softmax・補間・転送の時間は別に発生する。 [公式のTransformer](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/detection/models/transformer.py)

| VRAM の構成 | B=1 | B=2 |
| --- | ---: | ---: |
| FP16 backbone + head と FP32 RoPE buffer | 12.75 GiB | 12.75 GiB |
| 窓特徴の結合時に共存するFP16テンソル | 4.55 GiB | 9.11 GiB |
| 結合時の合計下限 | **17.30 GiB** | **21.86 GiB** |
| 窓特徴がFP32の場合の同じ箇所の合計 | 21.86 GiB | 30.96 GiB |
| CUDA context・allocator余剰・他の活性化 | 上記に別途加算。実測なし | 上記に別途加算。実測なし |

最終 `cat` では窓個別出力、窓の再配置、補間後の全体特徴、低解像度の全体特徴、連結先が同時に生きる。`C=16384, S=29184, S_global=3268` として `2×C×(5S+S_global)` バイト/画像。CUDA context はこの下限より前に `mem_get_info` の空き容量に反映される。projection後も、decoder の相対位置biasはFP16で1枚あたり `[8,1500,29184]` の約0.65 GiB。contiguous copy 等が加わり、encoder が SDPA の math 実装を選ぶ場合はスコア行列だけでさらに大きくなり得る。余裕あるGPUでのpeakは要smoke。現行機では半精度を仮定した下限が物理容量を超えるので、上限14 GiBの乱数probeは見送った。 [公式の窓実装](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/detection/models/windows.py) · [decoderの位置bias](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/detection/models/global_rpe_decomp_decoder.py)

RTX 5060 Ti の公称759 AI TOPSに対し、Blackwell表の sparse FP4 / dense FP16（FP32 accumulation）比16を使用し、約47.4 TFLOP/sをピークと仮定した。下表は容量制約を外した演算のみの参考値。ピーク比20–50%は所要の感度を見る仮定。利用できるGPUとkernelが決まればsmokeで更新する。 [RTX 5060 Tiの仕様](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/#specs) · [Blackwellの精度別演算性能表](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47)

| 対象 | 画像数 | ピーク想定 | ピーク比20–50% |
| --- | ---: | ---: | ---: |
| Forward 1枚 | 1 | 11.10秒 | 22.2–55.5秒 |
| 精度全件 B=1 | 6,844 | 21.11時間 | 42.2–105.6時間 |
| 固定速度 B=1 | 331 | 1.02時間 | 2.04–5.10時間 |
| 固定速度 B=2 | 662 | 2.04時間 | 4.08–10.21時間 |
| 参考。96枚全通過を330回繰り返す場合 | 31,680 | 97.72時間 | 195.4–488.6時間 |

既存harnessのwarm-up 30と計測 100×3 は、固定96画像から作る完全batchを順次巡回する。cold start 1回は別項目。B=1/2で96/48 batchを一巡し、計測対象は300/600画像。stage wall・model GPU・throughput・NVML peak delta・torch allocated/reserved peakは既存harnessの定義を適用する。 [固定速度プロトコル](../run-person-model-speed-baseline/README.md)

| ディスクまたは変換 | 見積もりと制約 |
| --- | --- |
| 公式重みセット | FP32で約27.38 GB（25.50 GiB）とZIP等の付加情報。転送用の一時コピーを併置すると約54.8 GB。本文の数字は実ファイル未確認の容量見積もり。 |
| 速度・精度出力 | 速度は既存96画像を参照。全画像・全top-kがpersonの場合で最大10,266,000行、JSONL で概算1–2 GB。 |
| ONNX | 13.69 GB（FP16）または27.38 GB（FP32）相当の重み。2 GB超は external data が必要。固定H/Wで窓の分割、動的なリサイズと `scaled_dot_product_attention`、proposalのtop-k、RPEを含む。小型CPUモデルで既存の `dynamo=False` / opset 19 を試し、`aten::_upsample_bilinear2d_aa` が未対応と判明した。アンチエイリアスを保つ現行exporterの別経路とTensorRT parserの対応は未確認。 [PyTorch ONNX external data](https://docs.pytorch.org/docs/main/onnx_export.html) |
| TRT16 plan / builder | FP16重み相当だけで約13.69 GB。checkpoint・FP32 external data・FP16 plan を置くと約68.5 GB（中間コピーを除く）。16,311 MiB の GPUには重みからの残りが約3.18 GiB。buildはこれに入力出力、tactic計測用バッファ、CUDA contextを要する。hostで典型的な重み2コピーをFP32で保持すると約51 GiB、1コピーずつFP32とFP16でも38.25 GiBで、WSL2の39 GiB上限に近い。engine側の融合で中間活性化が変わるため、PT16下限の数値はTRT16の実メモリと比較できない。実際のbuild・runtime・parityは未計測。 [TensorRT builder のメモリ](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html) |

## CPUで確認したこと

Python 3.11.15、PyTorch 2.13.0+cu130、torchvision 0.28.0+cu130。meta 構成でパラメータ数とH/Wを確認した。公式 `build_model` の小型構成と乱数重みで、ZIP mmapからの復元後の全state一致、CPU forward、person `1`、global top-k の順序、横長・縦長の入力の対応、元px復元、空検出を検証した。単体fixtureで非有限なraw logits/box、欠損・余分なキー、食い違う別名、SHA-256不一致、VRAM guardを検証した。

実データの疑似参照を既存 loader で開き、6,844画像・採点対象26,276人を確認。速度の96 BGRファイルは個別SHA-256、1920×1080、uint8を照合し、B=1/2の順序digestは公開protocolと一致した。固定入力のパスと公開ハッシュは[精度bundle](../run-meiji-multiview-player-evaluation/README.md)と[速度bundle](../run-person-model-speed-baseline/README.md)にある。

```bash
run=knowledge/runs/run-meiji-codetr-dinov3-detection
asset_dir=outputs/dinov3-assets
upstream="$asset_dir/source"
mkdir -p "$asset_dir"
git clone --no-checkout https://github.com/facebookresearch/dinov3.git "$upstream"
git -C "$upstream" checkout --detach 6876159a11b4df116f30f667f8c9888617df0751
export PYTHONPATH=.
.venv/bin/python -B "$run/dinov3_detr.py" --upstream "$upstream" inspect
DINOV3_TEST_UPSTREAM="$upstream" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -n 0 tests/unit/knowledge/test_dinov3_detr_comparison.py
```

CPU export probe は固定 B=1 の小型モデルを ONNX opset 19 に渡した。実行は終了値1で、`UnsupportedOperatorError` を確認。ローカルlog は `outputs/dinov3-assets/tiny-export.log`、SHA-256 は `0d8a5d70645bafd1e43f16569875f75c4614c2ba3fae7f253feb02f3b16798fc`。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B - <<'PY'
import runpy
from pathlib import Path

import torch
from torch import nn

fixture = runpy.run_path("tests/unit/knowledge/test_dinov3_detr_comparison.py")
torch.manual_seed(43)
parts = fixture["build_small_detector"](Path("outputs/dinov3-assets/source"))

class Raw(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, pixels):
        output = self.detector(list(pixels.unbind()))
        return output["pred_logits"], output["pred_boxes"]

with torch.no_grad():
    torch.onnx.export(
        Raw(parts.detector).eval(), (torch.zeros((1, 3, 96, 176)),),
        "outputs/dinov3-assets/tiny-b1.onnx", input_names=["pixels"],
        output_names=["pred_logits", "pred_boxes"], opset_version=19,
        dynamo=False, external_data=True,
    )
PY
```

## 公式重みを受領した後

正式配布元から受領した二つのファイルを元の名前で配置し、trusted digest を受領できた場合はそれと照合する。公開接頭辞と受領物の完全SHA-256を固定し、`DINOV3_BACKBONE_SHA256` と `DINOV3_HEAD_SHA256` に設定する。CPUで両 checkpoint の実サイズ・dtypeとキーを検査した結果を保存する。

```bash
backbone="$asset_dir/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
head="$asset_dir/dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth"
sha256sum "$backbone" "$head"
detector=(.venv/bin/python -B -u "$run/dinov3_detr.py" --upstream "$upstream"
  --backbone-weights "$backbone" --head-weights "$head"
  --backbone-sha256 "$DINOV3_BACKBONE_SHA256" --head-sha256 "$DINOV3_HEAD_SHA256")
"${detector[@]}" verify
```

RTX 5060 Ti の14 GiB上限ではCLIのpreflightが公式サイズを拒否する。別のGPUで条件の承認があり、メモリに余裕を確保できた場合は、共有training queueの専有枠で `smoke` を実行する。`PERSON_FIXED_INPUTS` は公開速度bundleのローカルディレクトリ、`DINOV3_CUDA_MEMORY_LIMIT_GIB` はそのGPU用に決めたallocator上限。先頭1画像を cold start、warm-up、計測に各1回使い、`smoke-b1.json` の成功・torch peak・NVML差分とログを照合する。

```bash
TRAINING_QUEUE_DIR="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.training_queue"
export TRAINING_QUEUE_DIR
printf -v queued_command '%q ' env PYTHONPATH=. "${detector[@]}" smoke \
  --inputs "$PERSON_FIXED_INPUTS" --backend pt16 --device cuda:0 \
  --cuda-memory-limit-gib "$DINOV3_CUDA_MEMORY_LIMIT_GIB" --output outputs/dinov3-smoke
bash .agents/skills/training-queue/scripts/training_queue.sh add "$queued_command" \
  --name dinov3-smoke --resource all --provider codex --session "$CODEX_THREAD_ID" --issue 2702
```

同じキュー・GPU・重み指定で、精度は `accuracy --source "$MEIJI_SOURCE" --benchmark "$MEIJI_PLAYER_EVALUATION" --output outputs/dinov3-accuracy`、速度は `speed --inputs "$PERSON_FIXED_INPUTS" --batch-size 1 --output outputs/dinov3-speed-b1` を指定する。いずれも `--backend pt16 --device cuda:0 --cuda-memory-limit-gib "$DINOV3_CUDA_MEMORY_LIMIT_GIB"` を付ける。精度のreceiptには固定条件、重みhash、upstream commit、runtime、既存schemaの予測hashと採点を出す。速度 B=2 は別条件・別ディレクトリ。PT32全件はスコープ外（ユーザー判断 2026-11-25）。

現行RTX 5060 Tiでの比較表にはPT16/TRT16とも欠測として記録できる。別GPUで公式サイズを試す場合、B=1は32 GiB級なら上記下限から余裕を確保しやすい。必要時間はそのGPUで再見積もりし、速度は別機材の条件として扱う。短辺1536は論文では65.4 AP、1920×1080で下限15.31 GiBのため14 GiB上限を超える。短辺1024は下限13.89 GiBでcontextと残りの活性化の余裕を要し、COCO APとMeiji精度も未確認。CPU offload は重みの移動を含むstage wallが別条件となる。機材変更または入力・実行方式の変更は親の採用判断に渡す。 [DINOv3 Appendix D.9](https://arxiv.org/html/2508.10104v1#A4.SS9)
