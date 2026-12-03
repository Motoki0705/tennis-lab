# #3103 続きの指示（親の mutation 検査で見つかったテストの不足を埋める）

親が `a7f182686` で mutation 検査を行いました。本番コードを1か所ずつ壊し、関連テスト373件（規則・得点・Clip Studio・point_outcome・統計）を実行しています。28件中24件は検出されました。次の4件は、すべてのテストが通ったまま残りました。どれも検証と候補の正規化の分岐で、テストがありません。

| 壊した箇所 | 変更内容 |
|---|---|
| `src/utils/tennis_rules.py` `ScoringRules.__post_init__` のソフトテニスの検査 | `self.point_scoring != "advantage"` の条件を消しても通る。JSTA で no-ad を拒否することを確かめるテストがない |
| `src/utils/tennis_match.py` `_orders` のソフトテニス通常ゲームの枠 | `((0, 1), (0,)) if server == "A" else ((0,), (0, 1))` を `((0, 1), (0, 1))` にしても通る。受け側の選手枠を正規化すること（候補の数）と、受け側に slot 1 を指定したら拒否することを確かめるテストがない |
| `src/utils/tennis_match.py` `MatchSetup.__post_init__` の JSTA ゲーム数 | 許可する集合に `1` を足しても通る。1ゲームマッチ（3・5・7・9 以外）を拒否するテストがない |
| `src/utils/tennis_match.py` `initial_states` の重複除去 | `tuple(dict.fromkeys(states))` を `tuple(states)` にしても通る。重なる初期仮説から同じ状態が二重に出ないことを確かめるテストがない |

## やること
1. 上の4件を、それぞれ検出できるテストを `tests/unit/utils/test_tennis_match.py` に追加します。本番コードの挙動は変えません。
   - JSTA の制約は、no-ad、`net_service_let=False`、`standard_set`・`final_set`・`match_tie_break_points`・`tie_break_end_changes` の指定をそれぞれ拒否すること（parametrize でよい）。
   - JSTA のゲーム数は、1ゲームと11ゲームを拒否すること。
   - 選手枠の正規化は、ソフトテニスのダブルスの通常ゲームで、初期状態の候補の数（サーブ側だけ2枠、受け側は1枠）を数で確かめ、受け側に slot 1 を指定すると ValueError になること。
   - 重複除去は、重なる2つの仮説（例: エンド未知と、エンド既知）を与えて、状態が重複しないことを確かめること。
2. 追加したテストが4件の mutation をそれぞれ検出することを、実際に1件ずつ壊して確かめ、元に戻します。結果を報告に書きます。
3. 関連テストと pre-commit を通し、push 前の規約テストを実行します（ローカルジョブで実行する場合は、job ID を `kind: "local"` で宣言して終了します）。通過したら同じ PR #3123 に push し、PR 本文の「実行証拠」に追記します。
4. 完全な HEAD と検証の結果を報告し、PR の CI の完了を待たずに `state: "done"` を返します。

## 規則
- 共有 `.venv` で `uv sync` を実行しません。analytics のテストに必要な依存は、`.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` を `PYTHONPATH` で渡します。
