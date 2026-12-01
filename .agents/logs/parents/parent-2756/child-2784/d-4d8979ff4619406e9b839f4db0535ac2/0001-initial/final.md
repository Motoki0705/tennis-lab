#2784 の人物系モジュールと骨格三角測量を `pipeline/components/people/` に移し、旧9パスを削除しました。実行対象の旧参照と pipeline 内の循環 import は0件です。標準レシピの39ノードの接続・IOと、人物対応・骨格・シーン・イベントの4成果物が基準版と一致しました。Ruff・mypy と焦点検証21件も通過しました。

初回の横断回帰は1,783件通過し、評価6件が旧 import、注釈1件が Python の `pidfd_open` 不在で失敗しました。評価が読み込む再現スクリプトを修正し、一時環境の Python 3.11.17 と PostgreSQL 17 で全1,790件を再実行中です。

`codex/parent-2756-issue-2784-primary` に検証対象ツリー `2d347bfd6089e41d7156dcbf69011e2db4dd9c1f` をステージ済みです。再実行の結果を受けてコミットし、先行 [#2794](https://github.com/Motoki0705/tennis-lab/pull/2794) の状態に合わせて ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T023958Z_e5d1ae101eef_i2784-final-regression"]}}