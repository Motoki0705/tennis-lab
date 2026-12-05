**E013 は無介入の正しい確定を維持しましたが、C20 の誤確定は減りませんでした。** 計測した `4e68cb1593786ea1ca7ace26127711b33f871512` を `codex/parent-3491-issue-3495-e010` に push し、リモートの HEAD を照合しました。 [実装コミット](https://github.com/Motoki0705/tennis-lab/commit/4e68cb1593786ea1ca7ace26127711b33f871512)・[子 issue の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7430685420)

診断では、無介入で2つ以上の観測群が単独で値を決めた現行141項目・新版144項目は、すべて一致しました。C20 の誤確定には、異なる単一値を出した観測群の組がありませんでした。候補では、同じ点で一方の観測群が確定値を一意に支持し、別群の最小費用経路がすべて具体的な別値を出す場合だけ保留する規則を、計測前にコミットしました。 [診断結果と観測源の一覧](https://github.com/Motoki0705/tennis-lab/blob/4e68cb1593786ea1ca7ace26127711b33f871512/outputs/e013/diagnosis-summary.json)

| モード | 無介入 M1・M2・M3（baseline と E013） | C20 正しい点項目（baseline → E010 → E013） | C20 誤った点項目（同順） |
| --- | --- | ---: | ---: |
| `unconstrained` | 28/47・34/47・25/46 | 7,812 → 5,730 → 7,774 | 167 → 11 → 167 |
| `match_complete` | 30/47・34/47・25/46 | 7,908 → 5,802 → 7,870 | 182 → 11 → 182 |

- 無介入の保留と誤確定は両モード0件。正解包含は47/47で、連結経路がありました。M4 は全条件で baseline と同値でした。
- E4 の誤確定は両モードで点項目20→13、試行項目3→2でした。保留した8項目はすべて誤確定でした。包含と連結を欠く5条件が残り、固定 `compare` は非劣性成立・`adopt: false` でした。
- C20 で保留したのは各モードで正しい点項目38件と試行項目3件でした。勝者反転・強・seed 44 の `clip_000` の誤確定は残りました。

主評価28条件と C20 の36条件は train で完了し、最大ピーク RSS 1,086,496 KiB・最大壁時計32.169秒でした。単体テスト86件と pre-commit が通過しました。実行コマンドと条件別の根拠を保存しています。`compare.json` の SHA-256 は `0924a47a065cdbc09354446263ebaa713715961b05f90e4812a2c91b85b79d17` です。 [実行証拠](https://github.com/Motoki0705/tennis-lab/blob/4e68cb1593786ea1ca7ace26127711b33f871512/outputs/e013/E013-evidence.md)・[条件別結果](https://github.com/Motoki0705/tennis-lab/blob/4e68cb1593786ea1ca7ace26127711b33f871512/outputs/e013/train-results.md)・[全出力の SHA-256](https://github.com/Motoki0705/tennis-lab/blob/4e68cb1593786ea1ca7ace26127711b33f871512/outputs/e013/sha256.txt)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}