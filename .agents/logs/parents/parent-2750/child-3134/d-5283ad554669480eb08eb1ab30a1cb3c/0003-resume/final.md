#3134の実装と計測記録をready PRで提出しました。

- 実装 `codex/parent-2750-issue-3134-primary`、HEAD `856442084856fd86df15cbc82741cbcce281a696`。[PR #3153](https://github.com/Motoki0705/tennis-lab/pull/3153)
- 計測記録 `codex/parent-2750-issue-3134-knowledge`、HEAD `0f04369fd7ddd1f6c13ba129f4a817bb923f847e`。[PR #3155](https://github.com/Motoki0705/tennis-lab/pull/3155)

明治multiview-v4の実イベント1件で、4モデル×144条件の全576件を計測しました。processor拒否と設定context長の超過はともに0件で、視覚tokenは306〜159,600でした。2秒・4 FPS・短辺448では、4視点の個別入力が4,896〜5,600 token、2×2タイルが1,224〜1,400 tokenでした。タイルの各視点の短辺は224画素です。視認性・分類精度は未評価で、学習VRAMは公表値からの試算です。[仕様表・計測JSON・再現手順](https://github.com/Motoki0705/tennis-lab/blob/0f04369fd7ddd1f6c13ba129f4a817bb923f847e/knowledge/runs/run-event-vlm-input-grid/README.md)

4モデルのassistant専用loss maskとCPT文書境界を含むテスト6件、pre-commit、push前の規約テスト210件が成功しました。記録HEADで48条件を再実行し、測定値と入力hashが保存JSONに一致しました。記録PRのKnowledge CIは成功、実装PRのCIは進行中です。

記録PRは実装ブランチをbaseにしています。実装のマージ後に記録PRをmainへ付け替え、両方のmain反映を確認できるよう、PR本文は `Refs #3134` としました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}