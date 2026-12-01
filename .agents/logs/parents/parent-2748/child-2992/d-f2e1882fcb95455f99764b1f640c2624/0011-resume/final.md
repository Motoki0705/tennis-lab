[PR #3025](https://github.com/Motoki0705/tennis-lab/pull/3025) に `e7220a07a8fb8606105a59317710efc77c64b579` を push し、検証欄を更新しました。

- 参照時刻を有限かつ厳密に昇順の `float64` に限定し、59.94 fps の半フレーム軸を `float16`・`float32` に丸めた入力を拒否するテストを追加しました。
- すべての先行区間との重なりを検査し、補正後の区間が順序通りで交わらないことを保証しました。短い中間区間を含む拒否例2件と、所属が一意になる受理例を追加しました。
- `Refs #2992` を保持し、GitHub の自動クローズ対象が空であることを確認しました。

単体215件（追加5件）、PostgreSQL 結合2件、境界検査48件、再現スクリプトのテスト7件が成功し、Ruff・mypy も通過しました。

固定 train 47本・val 11本の CPU 再実行で、現行・10候補・注釈基準の全指標とクリップ別採点、軌道11本の SHA-256 が初回・前回と一致しました。採用なしの結論も同じです。記録ブランチの HEAD `f40fc9277f64bc6f9d284695a4e30a80bb2b415f` に照合結果を push しました。 [再実行の記録](https://github.com/Motoki0705/tennis-lab/blob/f40fc9277f64bc6f9d284695a4e30a80bb2b415f/knowledge/runs/run-i2992-auto-ball-coverage/README.md#時刻照合の修正後の再実行)

[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46501317764) と [記録ブランチの検証](https://github.com/Motoki0705/tennis-lab/actions/runs/46501321077) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}