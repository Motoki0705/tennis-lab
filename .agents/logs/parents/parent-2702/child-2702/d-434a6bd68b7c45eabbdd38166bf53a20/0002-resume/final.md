DINOv3担当の実装をpushし、[ready PR #3192](https://github.com/Motoki0705/tennis-lab/pull/3192) を作成しました。ブランチは `codex/parent-2702-issue-2702-dinov3`、HEADは `b0341c8c139932336257f9f3eb3da685e82c045e` です。同じHEADでCIの起動を確認しました。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46703981801)

**RTX 5060 Tiでは、公式サイズのPT16はB=1でも容量を超えます。** FP16テンソルだけで下限17.30 GiBに対し、実機は16,311 MiBです。14 GiB上限でのGPU smokeは見送りました。TRT16は、小型の公式構成を使ったCPU検証で既存のONNX opset 19経路がアンチエイリアス付きリサイズを拒否しました。7Bの変換、engine build、parity、精度・速度は未計測です。 [見積もりと変換ログ](https://github.com/Motoki0705/tennis-lab/blob/b0341c8c139932336257f9f3eb3da685e82c045e/knowledge/runs/run-meiji-codetr-dinov3-detection/DINOV3.md)

公式ソースは `6876159a11b4df116f30f667f8c9888617df0751` に固定しました。

| 公式checkpoint | SHA-256接頭辞 | パラメータ数 | FP32テンソル推定バイト数 |
| --- | --- | ---: | ---: |
| `dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth` | `a955f4ea` | 6,716,043,264 | 26,864,173,184 |
| `dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth` | `b0235ff7` | 129,070,745 | 516,282,980 |
| 合計 | | **6,845,114,009** | **27,380,456,164** |

完全SHA-256・実ファイルサイズ・保存dtypeは受領待ちです。ライセンス上、内部評価は条件付きの利用許諾に含まれます。本番採用と配布時の追加条件は判断待ちです。再配布には同契約の適用と写しの添付が必要です。 [固定版DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)

アダプターは1920×1080を短辺2048・パッチ単位切り上げで2048×3648に変換し、公式の3×3窓＋全体画像、1,500 query、global top-k、COCO person ID `1` を使用します。元画像pxの `xyxy` とscoreを既存採点器へ渡します。補間は公開Plain-DETRに合わせてPIL bilinearを選びました。公式の検出評価dtypeと、公式重みによるFP16の数値安定性は未確認です。 [推論契約](https://github.com/Motoki0705/tennis-lab/blob/b0341c8c139932336257f9f3eb3da685e82c045e/knowledge/runs/run-meiji-codetr-dinov3-detection/DINOV3.md#推論と採点)

| 項目 | 見積もり |
| --- | ---: |
| 演算量 | 約527 TFLOPs/画像 |
| PT16 VRAM下限 B=1 / B=2 | 17.30 / 21.86 GiB |
| 6,844画像の精度計測 | 42.2–105.6時間 |
| 固定速度計測 B=1 / B=2 | 2.04–5.10 / 4.08–10.21時間 |
| 重み / 重み＋FP32 ONNX＋FP16 plan | 約27.38 / 68.5 GB |

時間はRTX 5060 Ti相当の演算性能を仮定した参考値です。容量制約を外し、推定ピークの20–50%を使っています。実測ではCUDA context、その他の活性化、前後処理も加わります。

**検証**は新規8件を含む関連pytest 71件が通過しました。pre-commit、ruff、mypy、ナレッジ検査も通過。`prepush` はアーキテクチャ参照4件と再現経路1件が通過し、pytest実行97.00秒、計測全体101.19秒でした。固定参照6,844画像・26,276採点対象と、速度用96画像の個別ハッシュ・B=1/2の順序も照合済みです。 [PRの実行証拠](https://github.com/Motoki0705/tennis-lab/pull/3192)

親の判断点は、現行比較でPT16/TRT16を欠測として扱うか、正式入手後に別GPUで公式サイズのsmokeを行うかです。後者の速度は別機材の条件になります。解像度縮小も別条件で、短辺1536でも下限15.31 GiBです。受領後の `sha256sum`、CPUの `verify`・小型fixture、共有queueの `smoke` の実行コマンドを記録しました。 [受領後のコマンド](https://github.com/Motoki0705/tennis-lab/blob/b0341c8c139932336257f9f3eb3da685e82c045e/knowledge/runs/run-meiji-codetr-dinov3-detection/DINOV3.md#公式重みを受領した後)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}