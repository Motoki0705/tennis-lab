# PR #2955 の続き（親から）: 待機した検証の結果、major 7、main の取り込み

## 1. 前のターンで宣言した、ローカルの検証ジョブの結果
3件とも、終了値0で終わりました。auto 再開は起動前に拒否されたため、親が手動で再開しています。

| job | 所要時間 | 結果 |
|---|---:|---|
| `c2-review-verified-v5` | 304.6 s | 69クリップの再実行。agreement 84,680 / compared 84,680。`summary matches the recorded metrics` |
| `c2-review-verified-pg` | 69.3 s | PostgreSQL 結合 33 passed。`db check` で `No new upgrade operations detected`。`0004 (head)` |
| `c2-review-verified-architecture` | 194.2 s | 境界検査 48 passed。`test_identity_linking_batch.py` 11 passed |

ログは `[local path]` の各 job ID の `output.log` にあります。

## 2. 兄弟の C1 はマージ済み
- PR #2957 は、merge commit `6408c0c67db0c2c529f84f38db81a7dde5649fc6` でマージされました。
  - Alembic `0004_point_outcome_gt` が main の head です。
  - `OutcomeGtPolicy`、`outcome_gt/serve_evidence.py`（試行ごとの判定根拠と `ServeEvidenceBasis`）、確定経路 `GT_SERVE_RETURN`・`GT_SERVE_ACE`・`GT_SERVE_NET_FAULT`・`GT_SERVE_VISUAL` を含みます。
- 記録 PR #2958（ノード 122）もマージされ、main の `knowledge/nodes/tennis_scene/.sequence` は 122 です。

## 3. やること
1. **main の取り込み**
   - `origin/main` を実装 branch に取り込み、衝突を解消します。
   - 本 PR の Alembic を `0005` に付け替え、`down_revision` を `0004_point_outcome_gt` にします。head が1本であることを確かめます。
   - downgrade の方針（major 3）は、C1 の `0004` の上でも成り立つようにします。
2. **major 7**（C1 の終了原因 GT とライン判定を、共通の入力方針に接続する）を、前回の指示どおりに実装します。要点:
   - C1 の `OutcomeGtPolicy` の GT の選択を、共通の `InputPolicy` から許可判定します。GT の表を読む前に判定し、確信度と出典をスナップショットに保存します。
   - Auto は、C1 の表を読まずに生成・根拠照会します。
   - `line_call` の事実から、形状特徴（打点高など）とライン判定を分離します。
   - 両方を適用した DB で、次を検証します: GT が許可した C1 の出典を使った生成・根拠照会、Auto で C1 の表を読まないこと。
3. **記録 PR #2956**
   - ノード番号を 121 から **123** に振り直します。新しいノードは base の `.sequence` 122 より大きくなければなりません（`kg_history.validate_identity`）。`.sequence` は 123 にします。
   - 新しい実装 HEAD で再実行し、数値と実装版のリンクを合わせます。
   - `kg_validate --check-summary --base-ref origin/main` と `kg_repro_paths` を通します。
4. **再検証**
   - 最終 HEAD で、次を通します: analytics 単体、PostgreSQL 結合、境界検査、`db check`、pre-commit、69クリップの GT・Auto の再実行。
   - 長い検証は `parent.local_jobs` で起動して `kind: "local"` で待機してかまいません。結果を受け取ったターンで照合を終えます。
5. PR #2955 と #2956 の本文を更新し、両 branch を push します。
6. 最終報告に、次を書いて `state: "done"` で終えます。
   - major 1〜7 の指摘ごとの対処（commit とテスト名）
   - 新しい完全な HEAD（実装と記録）
   - 検証の件数・所要時間
   - 数値の変化
   - C3 への影響。兄弟の C3（`claude/parent-2748-issue-2937`）は、本 PR の古い head `e837e982c` の上にあり、本 PR のマージ後に Codex が取り込みます。C3 が取り込むときに注意すべき契約の変更を、箇条書きで書きます。
