追加テストを push し、PR 本文の「実行証拠」に検出結果と実測を追記しました。HEAD は `906daa2109769e0153b594575c86aafa6c1c0ae6` です。 [PR #3123](https://github.com/Motoki0705/tennis-lab/pull/3123)

- 13ケースを追加し、親が指摘した4件の変異をすべて個別に検出しました。
- 本番コードの復元後、関連386件（13.13秒）と pre-commit の Ruff・mypy が通過しました。
- push 前の規約テストは277件通過しました（233.68秒）。

新しい HEAD の CI は起動待ちです。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46666790987)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}