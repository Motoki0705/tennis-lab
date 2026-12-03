#3283 の実装と予備測定を [PR #3371](https://github.com/Motoki0705/tennis-lab/pull/3371) にまとめ、レビュー可能な状態で公開しました。ブランチは `codex/parent-2748-issue-3283-primary`、完全HEADは `7f51f378427f032512dfbe70e227ebdaed5b0ea1` です。

- **無介入の照合**　全69本で再三角測量後の球NPY 345件とルールイベント列69本が一致しました。PostgreSQLから再生成した比較JSON全体・打者参照・入力監査も、C14の固定SHA-256と一致しました。削除したサーブをGTから復元せず、移動先に観測がない接触を保留するテストが通過しました。
- **予備測定**　事前登録 `e7bfdf0850b6a638ba409aecb0efd7050091ce6c` に従い、train・val の58本で34条件を実行し、112,522行の統計を保存しました。対照のseed間差は比較可能な値・上下限・分母で0でした。3Dを1%欠測させると、観測境界で勝者チームを確定できた点は31件から1〜3件に減りました。[32指標の確認表](https://github.com/Motoki0705/tennis-lab/blob/7f51f378427f032512dfbe70e227ebdaed5b0ea1/knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.csv)

単体523件、PostgreSQL結合6件、pre-commitが通過しました。PR HEAD の規約テストは223件通過（起動込み255.60秒）し、最新 main とのマージ結果でも作業ログ以外の差分と連番の重複がないことを確認しました。CIは起動済みです。許容値3欄は合意用に空欄とし、独立ラベルによる誤確定率の採点と本測定は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}