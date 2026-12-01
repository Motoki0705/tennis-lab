# #2992 続きの指示（記録の PR を作る）

PR #3025 の修正（head `e7220a07`）を、親が確かめました。
- レビューの例は、すべて拒否されることを再現しました。
- テストが通りました。
- 記録の集計は、初回と同一でした。

#2992 が記録より先に閉じないように、**記録の PR を先にマージ**し、そのあとで PR #3025 をマージします。PR #3025 の本文の閉じる指定は、親が戻します。この branch では触りません。

## やること
1. 記録の branch `codex/parent-2748-issue-2992-record`（HEAD `f40fc927`）に、最新の `origin/main` を merge します。
   - knowledge の番号が `origin/main` の `knowledge/nodes/tennis_scene/.sequence` と衝突する場合は、番号を振り直します。
   - knowledge の検証（`kg_validate`・`kg_repro_paths`）を通してから push します。
2. 記録の PR を作ります。
   - `--base main`、ready、本文は日本語。
   - **Issue を閉じる指定（`Closes`・`Fixes`・`Resolves` など）は書きません。** 「Refs #2992」とだけ書きます。
   - 本文に書くこと
     - knowledge のノードと run（`run-i2992-auto-ball-coverage`）の要約: 全長のチャンクボール、train/val の比較、採用なしの結論、次の候補（C9 #3021 で扱う）。
     - 実装との対応
       - 評価の部品は PR #3023（マージ済み）。
       - 時刻の対応の修正は PR #3025（未マージ、head `e7220a07`）。
       - 修正後の再実行で集計が一致したこと。
     - 検証（knowledge の検証の結果、再現の手順の確認）。
   - 本文に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 規則
- GPU は使いません。
- 共有 `.venv` で `uv sync` を実行しません。

## 最終報告
- 記録の PR の番号と head の SHA
- knowledge のノードの番号と、検証の結果
