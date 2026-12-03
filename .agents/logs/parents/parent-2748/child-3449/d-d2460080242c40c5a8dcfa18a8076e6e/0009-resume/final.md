新しい専用DB `tennis-c23-3449-rebuilt` にC21の対照を再構築し、C15の格納と統計生成を最初から通すジョブを投入しました。失敗したスコープ2とその出力は保全しました。既消費581秒を6時間の予算に計上しています。

起動・照合器・PostgreSQLのテスト16件が通過しました（9.02秒）。C15の74候補、最初の停止 `clip_011`、投影ハッシュ `998cfc46…`、統計セルと根拠の照合結果は待機中です。

担当ブランチのHEADは `317fb6783da5e9c3021e2ecea7b999167305d1a2` です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/317fb6783da5e9c3021e2ecea7b999167305d1a2/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T182708Z_04db103ed2ca_c23-rebuild-control-parity"]}}