PR #3025 の修正を `e7220a07a8fb8606105a59317710efc77c64b579` にコミットしました。

- 参照時刻は有限かつ厳密に昇順の `float64` に限定しました。59.94 fps の半フレーム軸で `float16` と `float32` が拒否されることを確認しました。
- 先行区間すべてとの重なりを検査し、補正後の境界が交差する入力を拒否します。短い中間区間を含む拒否例2件と、所属が一意になる受理例をテストしました。
- PR 本文は `Refs #2992` で、GitHub の自動クローズ対象は空です。

単体215件（追加5件）、PostgreSQL 結合2件、再現スクリプトのテスト7件が成功し、Ruff・mypy も通過しました。記録ブランチのローカル HEAD は `2ab041619d389c0b40b562fedfcd8fc47d175b37` です。

固定 train/val の CPU 再実行と境界検査を起動しました。結果を受け取ったら前回集計との差分を記録し、両ブランチを push して PR #3025 の検証欄を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T193458Z_9141fbc4d062_i2992-review2-train-val","20261130T193429Z_52fa4a8ec5ce_i2992-review2-architecture"]}}