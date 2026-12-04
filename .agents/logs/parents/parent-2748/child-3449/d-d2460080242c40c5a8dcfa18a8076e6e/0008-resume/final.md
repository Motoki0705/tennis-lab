ジョブ `20261203T180721Z_b63d32f06fd5_c23-c15-database-parity-retry` は終了値1でした。C15の74候補・88得点辺とS2・S3・S4を保存した後、候補窓の `source_event_ids` が欠けて統計生成で停止しました。C15の統計スナップショットは0件です。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/49bdb9a98d2165597d239690785906da8d322f4c/outputs/c23/control-parity-c15-retry/resume-c15.json)

修正を `49bdb9a98d2165597d239690785906da8d322f4c` にコミットしました。PostgreSQLを含む関連テスト29件が通過しました。読み取り専用の照合では、修正後の投影と保存済み投影の差は、74候補に追加する620件の接触参照だけでした。 [README](https://github.com/Motoki0705/tennis-lab/blob/49bdb9a98d2165597d239690785906da8d322f4c/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

保存済みC15スコープに接触参照と対応する投影ハッシュを反映し、統計生成から継続する承認をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}