正式レビューの3件を修正し、同じ [PR #3650](https://github.com/Motoki0705/tennis-lab/pull/3650) にpushしました。保存済み球観測v5の復元テストを追加し、廃止CLI専用の入力読込・比較処理を削除しました。#3114の再現リンクはCLIが揃う削除前のコミットに固定しました。

- ブランチ `codex/parent-3524-issue-3625-primary`
- HEAD `f095faf44245c32b9cec35f3f7e68061c5dafe6a`
- 関連pytest 81件、analytics 747件、prepush 440件、Ruff・mypyが通過しました。
- 固定V6 `clip_000` の356フレームで保存観測と公開SceneResult v5の10配列が一致しました。4視点の再三角測量と公開選手IDも照合しました。

PR本文を新HEADの検証結果で更新しました。[GitHub CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47538276046) は開始待ちです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}