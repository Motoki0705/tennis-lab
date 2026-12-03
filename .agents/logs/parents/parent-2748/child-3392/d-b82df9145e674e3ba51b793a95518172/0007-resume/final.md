major 4件の修正を [ready PR #3434](https://github.com/Motoki0705/tennis-lab/pull/3434) に push し、PR 本文に再検証の証拠を反映しました。branch は `codex/parent-2748-issue-3392-primary`、HEAD は `c5c3f014d4bff404ee19644b80d51d61f90e9347` です。

- サーバー・試行番号・勝敗を経路ごとに率の上下限へ渡し、`clip_039` の保留2件を未返球得点の集計と根拠照会に残しました。`clip_027` は終了原因を保留したまま終端イベントを確定し、ラリー2打球を再生成しました。
- 明治 V6 全69クリップの独立監査は差分0件でした。共通表のイベント参照138件と連結遷移364件の棄却理由を照合し、終端参照を削る結合テストでは欠落を検出しました。
- C19 取り込み後の C18 回帰出力と、`0009` 適用後の C14 比較 JSON は固定ハッシュと一致しました。C5 の31指標と C8 の32指標を再生成し、差表と照会例を更新しました。 [監査と再現記録](https://github.com/Motoki0705/tennis-lab/blob/c5c3f014d4bff404ee19644b80d51d61f90e9347/knowledge/runs/run-i3392-match-sequence-analytics/README.md)

対象テスト134件、pre-commit、push 前の規約テスト287件が通過しました。C22 の #3427 は確認時点で open です。PR CI は開始済みで、結果確認は親のレビュー進行へ引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}