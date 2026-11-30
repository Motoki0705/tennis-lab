[ドラフト PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) を更新しました。HEAD は `df02bb30d98432a62a7d366e3dfa77f652bd5c99` です。

旧版が読めた v1 の部分レコードと元のキーを保持し、v1 の排他操作では GitHub への要求前に業務データを検査するよう修正しました。隔離 checkout に `tl-registry` を配備し、テストの起動モックを runner に限定しました。登録時の掲示板連携は、索引で対象を探してから必要な記録を検証します。

契約試験20件を含む対象 pytest 61件、Rust workspace のテスト24件、Clippy、pre-commit が通過しました。agents_ops 全体13,350件は打ち切り条件なしで実行中です。[同じ HEAD の PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46338618939) も起動しました。

前回の c5 では、`register` の CPU p95 が2.58秒で目標の1.2秒を超えていました。全体試験の結果を確認し、C1 が main に入った後に同じ環境で比較計測します。PR は現在ドラフトです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T020457Z_7616d3422836_registry-agents-ops"]}}