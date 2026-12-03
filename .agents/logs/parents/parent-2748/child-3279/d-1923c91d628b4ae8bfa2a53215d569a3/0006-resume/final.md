main の `93c9275133a24a04d726ce3734bb67a18e6ea116` を取り込みました。統合コミットは `7598db04154d103dbcc9174b032f27803f7fbb7b` です。[PR #3313](https://github.com/Motoki0705/tennis-lab/pull/3313)

`auto_link_spans` と `sidecar_identity_spans` は、P軸の照合に `_matches_observed_tracks`、区間への変換に `_sidecar_spans` を使います。両 CLI の登録を残し、C15 の knowledge ノードとリンクを **180** に更新しました。

関連テスト179件が9.08秒で通過し、コミット時の ruff・mypy も通過しました。Auto の台帳・ID区間のバイト比較、C16 の固定ハッシュ照合、C15 の3条件の再現、規約テストを起動済みです。結果を確認してから同じPRへ push し、統合の節に証拠を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T021821Z_9fc268c826ab_issue-3279-integrated-auto","20261203T021821Z_2f1c9fd30e83_issue-3279-integrated-prepush"]}}