**10回再生の RSS が5%基準を超えたため、親判断が必要です。** `E4-5-s43` は同じ入力・同じプロセスで10回完走しました。終了時の現在 RSS は初回の 962,336 KiB から、2回目で +6.28%、最大で +12.36%、10回目で +12.25% でした。初回から10回目までに匿名メモリが 74,332 KiB 増え、ファイル記述子数と NumPy のマッピング数は一定でした。残る匿名メモリ増加の調査と再計測を続けるか、親の判断をお願いします。 [10回の計測記録](https://github.com/Motoki0705/tennis-lab/blob/3380b83b303e6e908d44f5c5154cc32ae22e89a6/outputs/i3490/c23-rss-ten.json)

- **開始保留** C20 の開始誤確定は69点中3件から0件になり、`clip_029`、`clip_034`、`clip_048` に `point_start_unresolved` が残りました。無介入の C18 主条件は実行情報を除いて差分0件でした。
- **停止の再現と出力照合** C23 の `E4-5-s43` で観測した最大 RSS は 3,675,608 KiB から 1,864,604 KiB に下がり、直後の `E4-5-s44` も完走しました。5条件×2方式で予測の SHA-256 が一致し、統計は実行 HEAD に依存する `generation` だけを揃えると JSON 全体の SHA-256 が一致しました。 [照合結果](https://github.com/Motoki0705/tennis-lab/blob/3380b83b303e6e908d44f5c5154cc32ae22e89a6/outputs/i3490/c23-parity.json)
- **ブランチと検証** `codex/parent-3490-issue-3490-primary` の HEAD は `3380b83b303e6e908d44f5c5154cc32ae22e89a6` です。関連回帰テスト、pre-commit、push 前の規約テスト99件は通過しました。5%基準の未達により、push と PR 作成は保留しています。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}