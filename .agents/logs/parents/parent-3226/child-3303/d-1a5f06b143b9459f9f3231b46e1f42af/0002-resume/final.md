#3303 の規約テストで失敗した依存境界と再エクスポートを修正しました。`codex/parent-3226-issue-3303-primary` の HEAD は `cc0211a415c2e4fc9036d73168e6d0b10214f89a` です。

修正後、対象13モジュールの境界検査、分割・中断・キャッシュの関連6テスト、コミット時の ruff・mypy が通過しました。固定7本について、再生で使う保存済み入力の依存参照も照合済みです。

規約テストの全件再実行と、固定7本の同値比較・計測を別々のローカルジョブに投入しました。実データでのバイト一致と短縮幅は未確認で、PRは両ジョブの結果を確認してから作成します。 [#3303 の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3303#issuecomment-7379551915)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T131530Z_0e02cd4c791d_i3303-prepush","20261203T131530Z_4b615abdffc7_i3303-fixed-seven-replay"]}}