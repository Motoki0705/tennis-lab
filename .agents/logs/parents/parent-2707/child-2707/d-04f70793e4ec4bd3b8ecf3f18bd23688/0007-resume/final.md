assets の `8318f9afcef1c714f3b5447463338887ad50a505` を競合なしで統合し、逐次推論・採点・速度計測をコミットしました。統合後の HEAD は `ce81302e1540ef7d9a73cbe1eb218434066f81e9`、branch は `codex/parent-2707-issue-2707-primary` です。push 前の規約テストと knowledge 検証をローカル job に登録しました。成功確認後に push します。

- `run_sequence.py`、`sequence_outputs.py`、`temporal_conditions.py` で、clip × camera ごとの reset、表示順入力、raw・track の保存と再読込、公式閾値と score ≥0.50 の採点を実装しました。検出 query のみの診断も出力し、track の観測と ID 指標には当該フレームの decoder 由来の行を使います。 [実行手順](https://github.com/Motoki0705/tennis-lab/blob/ce81302e1540ef7d9a73cbe1eb218434066f81e9/knowledge/runs/run-meiji-temporal-detr-detection/README.md)
- `temporal_speed.py`、`verify_temporal_onnx.py`、`TRT16.md` に、300定常サンプル、1,288フレームの長系列、host lifecycle を含む同期計測、実際の engine SHA-256 に結び付いた parity 検証を追加しました。 [速度 runner](https://github.com/Motoki0705/tennis-lab/blob/ce81302e1540ef7d9a73cbe1eb218434066f81e9/knowledge/runs/run-meiji-temporal-detr-detection/temporal_speed.py) · [TRT16 手順](https://github.com/Motoki0705/tennis-lab/blob/ce81302e1540ef7d9a73cbe1eb218434066f81e9/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md)
- `test_temporal_detection_run.py` に4件追加し、CPU テストは **97件成功、6.79秒**。pre-commit の Ruff・mypy も通過しました。実媒体のハッシュを全24系列で照合し、偽 detector で stride 1 の13,656入力と stride 2 の6,844入力から、各6,844採点画像の保存・再読込を確認しました。26,276参照BBoxの採点確認まで25.97秒でした。 [テスト](https://github.com/Motoki0705/tennis-lab/blob/ce81302e1540ef7d9a73cbe1eb218434066f81e9/tests/unit/tennis_scene/evaluation/player_pose/test_temporal_detection_run.py) · [assets 統合差分](https://github.com/Motoki0705/tennis-lab/compare/45cae67a4cb37680463e123d14fa5aef82141927...8318f9afcef1c714f3b5447463338887ad50a505)

| 条件 | 精度／速度 job の GPU 時間見積もり | VRAM | 予測出力 |
|---|---:|---:|---:|
| TAQ PT16 stride 1 標準・`qpn_interact_max_state=-1` | 各10.2–21.6分[local path] | 1–3 GiB | 各約410 MiB |
| TAQ PT16 stride 2 | 5.1–10.8分／精度のみ | 1–3 GiB | 約272 MiB |
| MeMOTR PT16 stride 1 標準・`long_memory_lambda=0`・`0.04` | 各17.1–34.1分[local path] | 1.5–4.5 GiB | 各約575 MiB |
| MeMOTR PT16 stride 2 | 8.6–17.1分／精度のみ | 1.5–4.5 GiB | 約383 MiB |
| TAQ・MeMOTR TRT16 標準 stride 1 | 精度13,656入力、速度1,678入力。build は各2–8分、3–12分の見積もり | smoke で測定 | 約410／575 MiB＋plan |

PT16 は初期化・デコード・CPU 採点を除く計画値です。速度比較は共通の stride 1 に揃えました。TRT16 の推論時間と VRAM は build・parity・smoke 後に更新します。実重みの実行と GPU queue 投入は人間の判断待ちです。

**速度差の切り分け**では、RF-DETR-L TRT16 の平均 wall 増分42.13 msのうち、前処理が35.81 ms、CUDA event 区間が3.24 msでした。DINO TRT16 は22.32 msの増分のうち前処理が16.55 ms、event 区間が0.38 msでした。DINO PT16 では event 区間の増分が19.48 msで、wall 増分27.39 msの約71%を占めました。pytest や ONNX 作業との時間帯の重なりは確認できましたが、保存ログから個々の遅延を特定プロセスに帰属させることはできません。今後は単フレーム対照と時系列モデルを同一の排他 GPU job 内で続けて測り、各条件の前後の loadavg とプロセス別 CPU 使用量を記録し、別の pytest・export・CPU バッチと重なった比較組を再計測する案です。 [8条件の内訳と再現手順](https://github.com/Motoki0705/tennis-lab/blob/ce81302e1540ef7d9a73cbe1eb218434066f81e9/knowledge/runs/run-meiji-temporal-detr-detection/BASELINE_TIMING.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T191536Z_0a24beb354c0_temporal-sequence-prepush"]}}