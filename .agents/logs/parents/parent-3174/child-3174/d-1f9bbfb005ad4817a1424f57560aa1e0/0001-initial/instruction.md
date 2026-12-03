# #3174 worktree期限削除の記録ID上書きを修正する

Issue #3174 の本文（原因・影響・Acceptance checklist）を読んでから着手する。対象は `.agents/ops/worktree_cleanup/` とそのテスト・README。

## 親が確認した原因

- `Cleaner.remove()`（cleanup.py L179-186）は `observed` の記録に `row.update(live, ...)` を行う。`live = self.current(row)` は `inventory.registrations()` の生の行で、`id` は `registration_id()` の再計算値、`admin_identity` も現在の観測値。
- `observe()`（L63-64）は一致した登録に保存済みの `id`・`admin_identity` を戻してから記録へ反映するが、`remove()` はそうしない。filesystem ID移行済みの記録（記録IDを引き継ぐ）は保存IDと再計算IDが常に異なり、`id != key` のstateが保存される。次回の `State()` 読込で `malformed worktree record` になり、以後の全実行が止まる。
- 実機では11-27の実行で6件（すべて `phase=deleted`）が `id != key` になり、11-28以降の日次実行が全て失敗している。

## 作業範囲

1. `remove()` が現在の登録から記録へ取り込む値を `observe()` と同じ方針に揃え、記録の `id`・`admin_identity` を保存値から変えない。`head` など登録から更新すべき値は引き続き更新する。`remove()` 以外にも登録の行で記録を上書きする経路（`row.update(live …)`・`record.update(row)` 等）がないか確認し、同じ問題があれば併せて直す。同じ処理が複数か所に必要なら小さな関数にまとめる。
2. `State.save()` が書き込み前に、読込時と同じ不変条件（key と `id` の一致などの既存検査）を適用し、違反なら `CleanupError` で失敗して既存の `worktrees.json` を変えない。検査は読込と保存で1つの関数を共有する。
3. 回帰テスト（既存の `tests/e2e/agents_ops/test_worktree_cleanup.py` や `test_worktree_identity_migration.py` の fixture を再利用する）:
   - 保存IDが `registration_id()` と異なる記録（移行済み記録、または事前に用意したstate）を注入時計で336時間後に期限削除し、削除成功後に同じstateで `scan`・`cleanup` が終了0になる。記録の `id` が保存key・隔離パス `.expired-<id>`・`results.jsonl` と一致する。修正前のコードでこのテストが失敗することを確認し、その事実をPRに書く。
   - 不正な記録（`id != key`）を保存しようとすると `CleanupError` になり、既存の `worktrees.json` の内容が変わらない。
4. README（`.agents/ops/worktree_cleanup/README.md`）に、記録IDは期限削除の全phaseで保存値を維持すること、保存時にも不変条件を検査することを、既存の記述と重複しない最小限の文で追記する。

## 範囲外（行わないこと）

- 実機のstate（`[local path]`）の修復・変更、`tl worktree-cleanup` / `spin worktrees` の実機実行、systemd unitの操作。実機の修復はmerge後に親が行う。
- 336時間で強制削除する方針・免除条件の変更。
- 破損した記録を読込時に自動修復するコード（一度限りの修復は親が手作業で行う）。

## 検証と受け渡し

- `.venv/bin/python -m pytest -n 4 tests/e2e/agents_ops/test_worktree_cleanup.py tests/e2e/agents_ops/test_worktree_generation_races.py tests/e2e/agents_ops/test_worktree_identity_migration.py tests/e2e/agents_ops/test_worktree_reference_gate.py tests/e2e/agents_ops/test_ops_control.py tests/e2e/agents_ops/test_cleanup.py` を通す（1分以上かかる場合は共通指示のローカルjobで起動して宣言する）。
- pre-commit を通してcommitし、共通指示の規約テスト（`scripts.ci_metrics.prepush`）を実行してからpushする。
- ready PRを日本語の本文で作成し、`Closes #3174` を書く。ただしAcceptance checklistの3項目目（実機stateの修復）はmerge後に親が行うため、PRでは「merge後に親が実施」と明記する。
- ready PRの番号・完全なHEAD・規約テストを含む検証結果（テスト件数・所要）を報告して、PR CI完了前に `state: "done"` を返す。
