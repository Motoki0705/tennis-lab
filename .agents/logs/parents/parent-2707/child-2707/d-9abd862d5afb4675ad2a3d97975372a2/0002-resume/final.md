TAQ-MOTR MixとMeMOTRの逐次推論adapterを実装し、`origin/codex/parent-2707-issue-2707-assets` にpushしました。完全HEADは `0dfdecc4f4b076153af8989cd8264a6266ee879a` です。同じHEADの[CPU CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46707001630)は起動済みで、確認時点では待機中です。PRは統合担当に引き継ぎます。

### 契約と成果物

- `reset(SeriesKey)` でclip・cameraごとの状態とIDを初期化します。`step()` は入力フレームの結果を即時に1件返し、`last_consumed_frame == source_frame`、`lookahead_frames=0`、`flush() == []` です。strideは呼び出し側が決めます。30ステップのtrack寿命は `describe()` に59.94fpsで約0.50秒、29.97fpsで約1.00秒と記録されます。[sequence_contract.py](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/sequence_contract.py)
- `RawRows` は閾値・lifecycle適用前の全有効queryを、元画像の `xyxy` と人物scoreの `float32`、query種別の `uint8` で返します。`TrackRows` は公式フィルタ後のBBox・score・camera-local ID・由来を返し、`raw_index` で同じフレームのqueryを参照できます。validatorはshape、dtype、有限値、座標範囲、参照範囲を検査します。[taq_motr.py](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/taq_motr.py) · [memotr.py](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/memotr.py)
- PT16ではbackbone・encoder・decoderをFP16 autocastで実行し、MSDAサンプリング・query更新・lifecycleをFP32に保ちます。固定commit・重み・configの照合、専用環境、資産の利用条件を同梱しました。TAQは公開Mix専用YAMLが見つからないため、重みとstrict一致した公式 `sportsmot_train.yaml` を使用しました。[msda.py](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/msda.py) · [setup_env.sh](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/setup_env.sh) · [ASSETS.md](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/ASSETS.md)

### 検証

Meiji `video_000/clip_003` の `cam0`、元フレーム `0–2` をCPU FP32で照合しました。両モデルとも公式推論の最終trackとBBox・scoreの最大絶対差が **0** で、IDも完全一致しました。リセット後はraw・track両方の全フィールドが完全一致しました。

| モデル | 実重みテスト | フレームごとのraw行数 | 証拠 |
| --- | ---: | --- | --- |
| TAQ-MOTR Mix | 1件成功、44.72秒 | 200 / 209 / 209 | [receipt](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/outputs/asset-audit/taq-motr-mix-adapter-final-parity.json) |
| MeMOTR | 1件成功、139.59秒 | 300 / 301 / 301 | [receipt](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/outputs/asset-audit/memotr-adapter-final-parity.json) |

MeMOTRのreceiptはTAQ専用テストfixtureを修正する前のHEADです。両receiptの実装4ファイルのSHA-256がpush済みHEADと一致することを確認しました。通常テストは **9件成功、4.62秒**。skipの3件は別途実行した実重み2件と、未実施のCUDAテスト1件です。コミット時のhookはパス条件で対象外だったため、ruff・mypyを直接実行して通過しました。最終HEADのprepush規約テストは1件成功、10.30秒でした。[test_temporal_adapters.py](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/test_temporal_adapters.py) · [test_temporal_upstream.py](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/test_temporal_upstream.py)

### 次の判断

- **PT16 smoke**は重みの利用可否の回答後に、[ASSETS.mdのコマンド](https://github.com/Motoki0705/tennis-lab/blob/0dfdecc4f4b076153af8989cd8264a6266ee879a/knowledge/runs/run-meiji-temporal-detr-detection/ASSETS.md)で固定MSDAバイナリと6連続フレームをモデル別に確認できます。RTX 5060 Ti・batch 1の事前見積もりはTAQが **1–3 GiB、45–95 ms/frame**、MeMOTRが **1.5–4.5 GiB、75–150 ms/frame** です。初期化を除く6フレーム分は約0.27–0.57秒[local path]。GPUとtraining queueの使用は0件で、PT16の動作・VRAM・速度は未実測です。
- **TRT16**は固定H/W・batch 1でGridSampleと既存MSDAプラグインのparityから着手します。次にquery・mask・memoryを明示的な入出力にし、可変query数、空状態、リセット、復帰を同じ連続入力で照合します。ホスト側ID・lifecycleも計測区間に含めます。
- **履歴感度の事前固定案**はTAQの `qpn_interact_max_state=1/-1` と、MeMOTRの `long_memory_lambda=0.01/0/0.04` です。TAQの `-1` はHQGへの履歴入力だけを外します。MeMOTRの `0` は長期EMAの更新を止め、`0.04` は直近の特徴の寄与を強めます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}