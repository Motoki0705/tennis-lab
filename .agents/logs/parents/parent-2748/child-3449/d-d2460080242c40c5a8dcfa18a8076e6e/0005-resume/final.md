再投入 `20261203T174157Z_b486980d0da7_c23-unedited-control-parity` は終了値1でした。保存済み出力を検証し、C15の固定出力とハッシュが一致し、C18のSQL監査は差分0件、C21の1,646セルと根拠はすべて一致しました。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/e06a4dfe9bcd1e3458d4b9d0a937145231b3220d/outputs/c23/control-parity/parity.json)

停止原因は、比較器がレポート直下の `generation` を比較対象に残していたことです。読み取り専用の検証で、実行コミットだけを固定C21の値に置き換えると、固定世代のハッシュが完全に再現されました。比較器を修正した `e06a4dfe9bcd1e3458d4b9d0a937145231b3220d` で、関連テスト2件と保存済み出力の比較が通過しました。 [README](https://github.com/Motoki0705/tennis-lab/blob/e06a4dfe9bcd1e3458d4b9d0a937145231b3220d/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

計算開始後の停止条件に該当します。保存済みの照合証拠を採用し、未実行のC15実験スコープのDB照合から継続する承認をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}