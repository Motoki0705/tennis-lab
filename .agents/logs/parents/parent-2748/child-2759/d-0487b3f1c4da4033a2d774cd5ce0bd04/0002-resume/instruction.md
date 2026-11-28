# PR #2769 正式レビュー major 指摘（3件すべて採用）の修正指示

正式レビュー（run `parent-2748-65441f2a685b4ee7bddee6b5260531d8`、HEAD `b11518eae36e640fa7573def42ee9c28d268edea`）で挙がった以下3件の major 指摘を**すべて採用**します。同一ブランチ・同一 PR (#2769) に対して修正し、テスト・再評価・PostgreSQL 結合テスト・`kg_validate.py`・pre-commit を通して push してください。

---

## 修正対象（全3件）

### 1. 球が1フレームしか見えない同側競合での誤確定リスクを保留にする
- 指摘 (`hitter.py:279`): 注釈の中心フレームだけ球が有効で前後速度を求められないケースにおいて、同側に手首距離 0.20 m の選手と、両手首が欠測し root 距離 1.32 m の選手がいる場合、`_decision` が競合選手の手首欠測によるスコア差を確定根拠にして前者を `resolved` にしてしまう。
- 修正:
  - 球が接触窓内で単一フレームしか有効でない（または前後速度が得られない）状況で、同側に root 観測等で到達圏近傍に存在し得るが両手首欠測のため打者候補から除外できない競合選手がいる場合は、無理に `resolved` にせず保留（`ambiguous` 等、明確な `rejection_reason` 付き）にする。
  - この組み合わせを既存の欠測テスト（`tests/unit/tennis_scene/analytics/test_hitter.py`）に追加する。

### 2. ネット際で3位以下の到達可能な反対側選手も保留判定に含める
- 指摘 (`hitter.py:296`): 球がネット面から 0.10 m のダブルスで、1位と2位が同側、反対側の選手が手首距離 0.78 m で到達範囲内でも、side 減点で3位になるとネット際保留判定（総合スコア2位のみ確認）をすり抜けて1位が `resolved` になる。
- 修正:
  - ネット際保留判定では総合スコア2位だけでなく、**順位にかかわらず到達範囲内にある反対側候補すべて**を判定対象に含める。
  - 4人のダブルスで反対側到達可能候補が3位以下になるケースを既存のネット際テストに追加する。

### 3. 欠落クリップと採用 shot の出典・属性不一致を DB 投入前に拒否する
- 指摘 (`db/hitters.py:123`): 実 V4 の 69 クリップに対し、DB 側が1クリップしか返さず、かつ shot の `status` が `certain` から `uncertain` に変わっていても、保存処理が正常終了してしまう。DB のクリップ集合を manifest の対象映像と突き合わせておらず、shot の比較対象に `status` やイベント component の SHA-256 照合が抜けている。
- 修正:
  - 保存前照合を強化し、以下を検証して不一致・欠落があれば例外で拒否し、トランザクション内で一切の書き込みを残さないこと：
    1. DB の `clips` 集合が manifest の対象クリップ集合と過不足なく一致すること（明示的な subset 指定がある場合を除き、欠落クリップがあれば拒否）。
    2. 各クリップの採用 shot 集合について、`source_event_id`・`frame`・`kind`・`subtype`・`status`・`frame_uncertainty`・`court_side` を厳密に照合すること。
    3. `clips.annotation_sha256` や `ball_events.provenance_json` に記録されるイベント component の SHA-256（#2767 の `ingest/store.py` 契約とも整合するキーを確認・照合。component SHA-256 が DB 側にある場合は必ず一致検証し、不一致なら拒否）を照合すること。
  - PostgreSQL 結合テスト (`test_hitter_postgres.py`) に「クリップ欠落」「shot の `status` 不一致」「イベント component SHA-256 不一致」を拒否しロールバックで書き込みが残らない検証ケースを追加する。

---

## 再評価・ナレッジ更新・検証条件
1. **既存の独立確認 GT（`visual_ground_truth.csv`・`visual_audit.json`）は一切変更せず**、修正後のルールで `val` 11クリップおよび `test` 11クリップの評価を再実行すること（ルール論理が変わる場合は `rule_version` を適切に更新し、`val_evaluation.json`・`test_evaluation.json`・`knowledge/runs/run-i2759-v4-hitter-rule-eval/README.md`・`knowledge/nodes/tennis_scene/000110-run-i2759-v4-hitter-rule-eval.md`・`knowledge/summary.md` を最新結果と完全一致させること。val 固定閾値・test 未調整評価の規律を維持する）。
2. 共有 `.venv` 自体は変更せず、ロック固定追加依存を一時ディレクトリから参照し、専用 Compose（`POSTGRES_PORT=15459 docker compose -p tennis-analytics-2759 up -d --wait`）で PostgreSQL 結合テストと全69クリップ 330 件の保存・再実行（更新0件）を再検証する（完了後に Compose 停止）。
3. ユニットテスト・PostgreSQL 結合テスト・`kg_validate.py --check-summary --base-ref origin/main`・pre-commit（Ruff・mypy `--follow-imports=skip`）をすべて通す。
4. 同一ブランチ `codex/parent-2748-issue-2759-primary` に commit・push し、PR #2769 本文の HEAD・実行証拠・最新評価数値を更新した上で、新 HEAD SHA と各指摘（1〜3）の対処・検証結果を報告し、PR CI 完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` を返す。
