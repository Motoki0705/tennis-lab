本番の `InferenceRecorder` を別プロセス採取に接続し、最新main `a8ec704dd54c907bfdbb0ed459b4d2829e5fc713` を基点に `c4871df9e583a9be5b8aa778f50d838e6de35de4` へコミットしました。C1の注記とキャッシュ互換表も含めています。

関連117テスト、Ruff・mypyのpre-commit、knowledge検証が通過しました。変更後の外部計時、`recording.json` の項目比較、固定mainで生成した `clip_027` のstoreの `cached` 判定は、登録したCPUジョブで確認します。

push前の規約試験は対象を選択済みです。実行とready PR作成は受入計測の結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T180855Z_c619cd7be906_i3450-recorder-qualify"]}}