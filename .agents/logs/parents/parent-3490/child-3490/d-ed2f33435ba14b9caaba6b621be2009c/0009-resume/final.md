[PR #3512](https://github.com/Motoki0705/tennis-lab/pull/3512) に正式レビューの major 2件を push し、本文を最終 HEAD の検証結果で更新しました。ブランチは `codex/parent-3490-issue-3490-primary`、HEAD は `6e486b5739bd5b7efa56fc2ee98206a9995ca4f9` です。

- `5738c7191a964be2d1053698386fe70fb896e33e` で、リターンが先に残る欠測ケースの開始を保留し、40フレームの後続サーブを照合用アンカーとして保持しました。投影と PostgreSQL への格納を検証しました。
- `6e486b5739bd5b7efa56fc2ee98206a9995ca4f9` で、既存スキーマの取り込みキーを使って結果を `match_sequence.v2` として保存しました。同じ入力と所有者で旧世代を保持したまま再取り込みできることを PostgreSQL で確認しました。

C20 の開始誤確定は69点中0件でした。`clip_029`・`clip_034`・`clip_048` は `point_start_unresolved` を保持し、追加で保留になった点は0件です。C18 は実行情報を除いて差分0件でした。

C23 の10回連続再生では、解放後の現在 RSS が初回から最大 **+4.9626%** で、全回5%以内でした。開始修正だけの比較用コミット `640d80bf5334a41472727361e3aea4223c7b2115` と照合し、5条件×2方式の予測と統計の SHA-256 が一致しました。統計は実行 HEAD に依存する `generation` だけを揃えています。

単体58件、PostgreSQL 統合18件、pre-commit、push 前の規約テスト100件が通過しました。GitHub の [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47372883628) と [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47372883626) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}