# #3339 実機確認用の読み取りだけの調査

このターンは、親が「2件を担当するセッションに、2件目の親のワーカー結果の通知が親番号付きで届くか」を確かめるためのもの。調査の中身は小さくてよい。

## やること

1. repo を変更しない。commit・push・PR・Issue コメントを作らない。
2. 次の2点を調べて報告する。
   - `git rev-parse origin/main` の完全な SHA。
   - `.agents/skills/parent-session/references/ownership.md` の「どこから始めるか」の節の最初の1文。
3. 報告は日本語で短く書き、`state: "done"` で返す。

テストやビルドは実行しない。数分で終える。
