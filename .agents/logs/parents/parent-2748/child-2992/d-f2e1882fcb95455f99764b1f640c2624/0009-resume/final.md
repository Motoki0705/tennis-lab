正式レビューの3件を修正し、`main` 向けの ready PR を作成しました。実装 HEAD は `96d286ef7230a5bdc1fb55fabb0d1ae6c1ffbdd8` です。 [PR #3025](https://github.com/Motoki0705/tennis-lab/pull/3025)

- 半フレームの等距離では手前のサンプルを選びます。59.94 fps の半フレームずれで全フレームが一度ずつ対応し、異なる FPS でも実観測・補完・欠測が保持されることを確認しました。
- 隣接区間は参照軸上の境界を共有し、境界フレームは後ろの区間に属します。後ろのサンプルが欠測なら、そのまま欠測になります。
- 検索前に、時刻配列が有限かつ厳密に昇順の浮動小数点配列であることを検証します。降順の `uint64` も拒否します。

v5 の train 47本・val 11本を CPU で再評価し、現行・10候補・注釈基準の全指標とクリップ別採点、軌道11本の SHA-256 が前回と一致しました。現行と全候補で終了原因・得点チームの判定は0件で、採用なしの結論も同じです。照合結果を記録ブランチの `73c429f92798ac705cf17d9da740913994a5d5ea` に反映し、push 済みです。 [再実行の記録](https://github.com/Motoki0705/tennis-lab/blob/73c429f92798ac705cf17d9da740913994a5d5ea/knowledge/runs/run-i2992-auto-ball-coverage/README.md#時刻照合の修正後の再実行)

単体210件（追加8件）、PostgreSQL 結合2件、境界検査48件、再現スクリプトのテスト7件が成功し、Ruff・mypy も通過しました。PR CI は実行中です。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46493864926)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}