[#2888](https://github.com/Motoki0705/tennis-lab/pull/2888) は ready です。最終HEADでの検証結果と `Closes #2789` をPR本文に記録しました。

- branch は `codex/parent-2756-issue-2789-primary`、HEAD は `773c017370244b09ad873dc75156718b7534be62`、base は `main` の `d648f56c911a523e465aa224d767ef00ebb12e95` です。
- 342モジュールを監査し、禁止された直接 import は実行時・型検査用ともに0件でした。旧パス57件を照合し、境界テストを22件から33件へ拡充しました。Tennis Scene と pipeline のREADMEも現行配置に同期しました。
- 横断 pytest 2,715件（1,139.85秒）、video batch CLI 2件（42.82秒）、PostgreSQL 17結合20件（20.13秒）が通過しました。CLI 29入口、Hydra 11設定、静的UI、Ruff・mypy も確認済みです。
- 実データの frozen V4 は69クリップ・829ファイルを照合しました。実 `projects.json` と、代表2クリップのV4・V5、選手同一性サイドカー、型付き component artifact を読み込めました。
- Python 5ファイルの変更で全体のソース digest が変わり、標準系・代替 recipe・`multiview_scene` が再計算対象です。`multiview_pose`・`multiview_tracking` の範囲 digest と互換 manifest 12件は一致しました。#2827 の単独HEADには旧パスが残りますが、#2888 との仮マージでは境界違反0件でした。

GPU実動画推論と運用キャッシュの再生成は未実施です。required CI と統合レビューは親側へ引き継ぎます。[実行中のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46239495939)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}