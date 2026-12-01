[PR #3123](https://github.com/Motoki0705/tennis-lab/pull/3123) 向けに `test_tennis_match.py` の13ケースを追加し、`906daa2109769e0153b594575c86aafa6c1c0ae6` にコミットしました。差分はテスト1ファイルです。

4件の変異を個別に適用し、すべて検出しました。

- JSTA の no-ad と1ゲームマッチを許可すると、それぞれ `ValueError` が発生せずテストが失敗しました。
- 通常ダブルスで受け側にも選手枠を広げると、A・B ともに候補が2件から4件に増え、不正な枠指定の拒否テストも失敗しました。
- 重複除去を外すと、重なる初期仮説から3件の状態が返り、期待する2件との差を検出しました。

本番コードを復元した状態で関連386件（13.13秒）と pre-commit の Ruff・mypy が通過しました。規約テストを実行中です。通過確認後に同じ PR へ push し、本文の「実行証拠」に追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T141706Z_e6eaa093ebc3_issue-3103-prepush-mutation-tests"]}}