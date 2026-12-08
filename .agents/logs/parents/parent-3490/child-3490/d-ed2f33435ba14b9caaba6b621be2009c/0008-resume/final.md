PR #3512 の major 2件を `codex/parent-3490-issue-3490-primary` にコミットしました。 [PR #3512](https://github.com/Motoki0705/tennis-lab/pull/3512)

- `5738c7191a964be2d1053698386fe70fb896e33e` で、32フレームのリターンが残る欠測ケースの開始を保留し、40フレームの後続サーブを照合用アンカーとして保持しました。投影と PostgreSQL への格納の両方を検証しました。
- 最終 HEAD `6e486b5739bd5b7efa56fc2ee98206a9995ca4f9` で結果版を `match_sequence.v2` に上げました。同じ入力と所有者で、旧世代の行を保持したまま新世代を保存できることを PostgreSQL で確認しました。既存のスキーマで対応できました。

関連テスト58件、PostgreSQL 統合テスト18件、両コミットの pre-commit が通過しました。

最終 HEAD の C18・C20 再生、C23 の RSS 10回計測と SHA-256 照合用の再生、push 前の規約テストを投入しました。SHA-256 の比較元は開始に関わる変更だけを含む `640d80bf5334a41472727361e3aea4223c7b2115` です。受入結果を確認してから push と PR 本文の更新に進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T154756Z_81804f94ca06_i3490-review-starts","20261204T154756Z_24e4eef67138_i3490-review-parity-before","20261204T154756Z_43ef1b932502_i3490-review-parity-after","20261204T154756Z_bd99aee08ad6_i3490-review-rss","20261204T154756Z_51615db75b3d_i3490-review-prepush"]}}