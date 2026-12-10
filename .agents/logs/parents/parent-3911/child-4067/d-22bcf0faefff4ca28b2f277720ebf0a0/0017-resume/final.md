[PR #4081](https://github.com/Motoki0705/tennis-lab/pull/4081) の既定配信を共通ベースLoRAにし、1つの vLLM プロセスにM2の4モデルが登録されることを確認しました。応答とJSONLに配信形式が入り、統合BF16は明示して選べます。検証したHEADは `b769713d65911d96d8ff3a9324df82387a9e28b3` です。

**親の判断事項は m2-base の95%受入です。** 既定配信は60/64（93.75%）で1件不足しました。A1のLoRA配信は62/64（96.875%）で、統合BF16より2件多く一致しました。配信形式の見直し条件には該当しません。

| 比較 | m2-base 厳格／生出力 | m2-a1-e03 厳格／生出力 |
| --- | ---: | ---: |
| 保存A100 ↔ RTXオフライン | 58/64／46/64 | 61/64／61/64 |
| 保存A100 ↔ BF16配信 | 60/64／55/64 | 60/64／60/64 |
| 保存A100 ↔ LoRA配信 | 60/64／55/64 | 62/64／62/64 |
| RTXオフライン ↔ BF16配信 | 62/64／55/64 | 63/64／63/64 |
| RTXオフライン ↔ LoRA配信 | 62/64／55/64 | 63/64／63/64 |
| BF16配信 ↔ LoRA配信 | 64/64／64/64 | 62/64／62/64 |

m2-base のLoRA欄は指示どおりBF16配信の結果を使いました。RTXオフラインは両モデルとも同時24件・バッチ上限32,768で完走しました。保存A100との厳格不一致は6件と3件で、うち4件と3件はBF16配信でも不一致でした。評価経路でも差が生じており、GPU・依存ライブラリ・バッチ構成それぞれの寄与は未分離です。入力動画を配置して各1回再試行し、GPU占有は計23分56.39秒でした。 [全不一致IDと実行ログ](https://github.com/Motoki0705/tennis-lab/pull/4081#issuecomment-7564049814) · [子Issue #4067の記録](https://github.com/Motoki0705/tennis-lab/issues/4067#issuecomment-7564066768)

関連167件、pre-commit、push前の規約テスト278件が通過しました。GitHubのVercelチェック2件は失敗を報告し、リンク先はビルド上限の案内です。#4081は #4021 に先行して取り込めます。DB QAで評価と同じ固定JPEGを使う経路のmain確認は、両PRのマージと続行指示が揃ってから行います。 [PR本文の検証と依存関係](https://github.com/Motoki0705/tennis-lab/pull/4081)

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4081,"head":"b769713d65911d96d8ff3a9324df82387a9e28b3","verification":[{"status":"passed","summary":"ローカル評価は両モデルとも同時24件・バッチ上限32768でval64件を完走し、全6組の厳格一致・生出力一致を集計"},{"status":"passed","summary":"共通ベースLoRAで4モデルを単一vLLMに登録し、A1の応答・ログの形式表示と保存A100に対する厳格62/64を確認"},{"status":"failed","summary":"m2-base既定配信は保存A100に対して厳格60/64で95%に1件不足"},{"status":"passed","summary":"公開HEADで関連167件、pre-commit、push前規約テスト278件が通過"},{"status":"not_run","summary":"両PRマージ後のmainにおけるDB QA固定JPEG配信の確認"}]}