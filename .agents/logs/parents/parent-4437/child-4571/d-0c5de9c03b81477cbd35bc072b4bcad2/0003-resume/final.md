出自別のpose読込と両レビューの切替を`ba306188d`にコミットしました。rawに関節点がない場合は人物枠だけを表示します。保存先はストレージ規約に従い、`data/player_detection/poses-{web,tracknet,meiji}`としました。

単体テスト84件、JavaScriptテスト18件、pre-commitが合格しました。TrackNetの実データ2件でも一時移行後のposeのSHA-256が一致しました。

**#4570との統合課題が1件あります。** 統計側が旧readerを呼ぶため回帰テストが失敗しています。[担当Issueに記録しました](https://github.com/Motoki0705/tennis-lab/issues/4571#issuecomment-7659282731)。

全501件の移行・実データ検証、関連テスト、prepushの3ジョブを起動しました。再開後に結果を確認し、push・PR作成・CI比較へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T202840Z_c4ba5f142459_i4571-pose-rebind","20261212T202841Z_031941fd72ab_i4571-pose-regressions","20261212T202841Z_98e6b1d449f7_i4571-pose-prepush"]},"pr":null,"head":"ba306188d3eb5f897dfe30268a7e2fb7489faa50","verification":[{"status":"passed","summary":"pose・両レビューの単体テスト84件、JavaScriptテスト18件、追加のHTTP・公開・再利用テスト7件、pre-commitのruff・mypy合格"},{"status":"passed","summary":"TrackNetの実データ2件で関節点あり・人物枠のみのrawを検証し、一時移行後の採用pose SHA-256が一致"},{"status":"failed","summary":"#4570担当のdataset_statistics/pipeline.pyが旧readerを呼び、test_pose_integrity_and_frame_alignmentが引数不足で失敗。統合時に対応が必要"},{"status":"not_run","summary":"全501件の移行と両レビュー実データ確認、最終回帰テスト、prepushは独立jobの結果待ち。push・PR作成・CI比較は未実施"}]}