# #2702 primary 第11ターン: knowledge node の追加

第10ターンの結果（HEAD `26ce556ada5a006bc868172f0e5609a1446298a3`、PR #3197 ready、`Closes #2702`）を受け入れる。

親が点検したところ、run dir `knowledge/runs/run-meiji-codetr-dinov3-detection/` を参照する knowledge node が無く、summary.md もこの結果を参照していなかった。既存比較には node `knowledge/nodes/player_detection/000011-run-meiji-player-model-comparison.md` がある。完了条件5（knowledge への記録）を満たすには、正式レビューの前にこの run の node が要る。

## やること

`.agents/skills/knowledge-control/SKILL.md` と `references/record.md` の "Manual run and group"・"Finish the draft" に従う。

1. **node を作る**
   - `kg_new.py --type run --task player_detection --id run-meiji-codetr-dinov3-detection` で node を作る。title、provider、status を付け、allocator の `.sequence` も commit する。
   - 000011 と同じ粒度で、config（評価・速度 manifest の SHA-256、GPU、backend、B=1、計時の条件）、主要な metrics、repro（command と commit）を実値で埋める。
   - 本文には次を書く。
     - 要約
     - 既存比較との比較
     - TRT16 を診断点とした判断
     - DINOv3 7B の欠測（選択肢 B、人間の判断 2026-12-02）
     - 次に有効な実験
   - 無い値は作らない。
2. **既存 node との関係を付ける**: relation registry の型で、000011（run-meiji-player-model-comparison）など既存の node と関係を付ける。
3. **summary.md への影響を判断する**
   - summary.md の player_detection の節（「検出・統合姿勢の置換候補」）と照らして、`summary_impact` を決める。
   - 現在の判断（置換候補、残る確認）が変わるなら `updated` とし、同じ変更で該当箇所を書き換える。追記ではなく置き換え、node へリンクを張り、文字数の予算を守る。
   - 変わらないなら `none` とし、関係を node 本文に書く。
4. **検証して push する**
   - merge-base に対して `kg_validate.py --check-summary` を流し、ERROR 0 を確かめる。merge-base は `git merge-base HEAD origin/main`。origin/main と直接比べると、main 側で追加された run が「削除」と誤検出される。
   - pre-commit、関連テスト、pre-push の規約テストを通す。
   - commit・push し、PR 本文の完了条件5の根拠に node へのリンクを足す。
5. `done` で返す。最終報告には、push した HEAD、`summary_impact` とその理由、検証結果を書く。

GPU は使わない。primary worktree と Co-DINO の assets は消さない。
