#3754 の実装と明治 V6 の比較記録を、`main` 向けの ready PR として公開しました。

- 実装 [PR #3769](https://github.com/Motoki0705/tennis-lab/pull/3769) · `codex/parent-3714-issue-3754-primary` · `5072f68b72c3d53cbe625363638ad344c6123dbf`
- 記録 [PR #3770](https://github.com/Motoki0705/tennis-lab/pull/3770) · `codex/parent-3714-issue-3754-knowledge` · `90d5d5d96ac3113953e0a692f4be76d5779e4261`

| split | 旧版 | 新版 | 独立参照との一致 |
|---|---:|---:|---:|
| train | 1,574 | 1,492 | 47/47 |
| val | 419 | 400 | 39/39 |
| test | 0 | 0 | — |

新版の1,892問はすべて台帳の確定事実に基づき、全問の根拠IDを照合しました。7問追加・108問削除で、対応した1,885問の正解は一致しました。最大の減少は同一選手・ペア比較の train 18問・val 6問で、接触の保留により連続打球を確定できなかったためです。#3694 の終了原因14件では、両版で同じ8件を出題しました。

旧版1,993問は監査用と #3696 用の両構成で再生成し、保存済みファイルとのバイト一致と既存の読込経路を確認しました。QA 側に残る条件は、split と重複の検査、連続打球などの設問成立条件、動画窓、カメラ選択です。[README](https://github.com/Motoki0705/tennis-lab/blob/5072f68b72c3d53cbe625363638ad344c6123dbf/src/tasks/event_vlm/db_qa/README.md)

回帰テストは1,206件合格・25件スキップ、push 前規約テストは289件合格しました。Ruff・mypy、`kg_validate.py`、`kg_repro_paths.py` も通過しました。`clip_006` の勝者側QAは台帳の確定値から生成されましたが、人手判断との食い違いが残るため参照未確定に計上しています。

- [比較 JSON](https://github.com/Motoki0705/tennis-lab/blob/5072f68b72c3d53cbe625363638ad344c6123dbf/outputs/issue-3754/comparison.json) の SHA-256 は `9e9c54a5c1b833e05fd56758483cb8e139e05bcf8ed3cc25ad2161baa5b4852d`
- [新版 manifest](https://github.com/Motoki0705/tennis-lab/blob/5072f68b72c3d53cbe625363638ad344c6123dbf/outputs/issue-3754/meiji-v6-db-qa-ledger-v3/manifest.json) の SHA-256 は `b6705e83347c37728d56bb61ab6b248944da22f5837bfe23d5765f26651cfb9e`。[全13ファイルの SHA-256](https://github.com/Motoki0705/tennis-lab/blob/5072f68b72c3d53cbe625363638ad344c6123dbf/outputs/issue-3754/SHA256SUMS)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3769,"head":"5072f68b72c3d53cbe625363638ad344c6123dbf","verification":[{"status":"passed","summary":"実装HEADでEvent VLM・analyticsの回帰1,206件合格・25件スキップ。push前規約テスト289件とpre-commit Ruff・mypyが合格"},{"status":"passed","summary":"明治V6の新版1,892問の根拠IDを全件照合。独立参照はtrain 47/47・val 39/39で一致。test生成0問"},{"status":"passed","summary":"旧版2構成を保存済みファイルとバイト一致で再現。#3696の学習・val読込と既存動画バンドルを確認"},{"status":"passed","summary":"記録PR #3770のHEAD 90d5d5d96ac3113953e0a692f4be76d5779e4261 でkg_validateとkg_repro_pathsが合格。再現成果物13ファイルのSHA-256が一致"}]}