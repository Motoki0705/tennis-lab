[PR #3313](https://github.com/Motoki0705/tennis-lab/pull/3313) に push し、統合の証拠を本文に追記しました。最終 HEAD は `9faa1d500e41836ae4afd859fa8036280a2f3415` です。PR はマージ可能で、CI は実行中です。

統合コミット `7598db04154d103dbcc9174b032f27803f7fbb7b` で、`auto_link_spans` と `sidecar_identity_spans` が `_matches_observed_tracks` と `_sidecar_spans` を共有するようにしました。両 CLI の登録を確認し、C14 が180番を使ったため C15 の knowledge ノードを **181番** に更新しました。

- **既存 Auto** — V5 の oracle・observed、V6 の observed で、各69クリップの C4 スコア台帳と選手 ID 区間が統合前後でバイト一致しました。
- **C16** — 2条件の候補 JSON と監査 JSON の SHA-256 が固定値と一致しました。
- **C15** — 3条件とも各69クリップの保存出力と一致しました。主条件は勝者側36/36件、サーブ照合85/94件、得点後の正解候補包含11/69件で、`clip_011` で停止し再開は0回でした。

関連テスト189件（8.22秒）、PostgreSQL 結合4件（19.70秒、警告2件）、push 前の規約テスト293件（308.49秒）が通過しました。pre-commit の ruff・mypy と knowledge 検査も通過しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}