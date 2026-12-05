E010 を `codex/parent-3491-issue-3495-e010` に push し、計測した HEAD `abda0e3b1efb6575ebbc18a7e90877e8b504baf2` と GitHub 上の参照が一致することを確認しました。勝者観測の反転による誤確定は両モードで全件保留になりました。無介入でも正しい確定が大きく減り、固定 `compare` では非劣性を満たしませんでした。 [実装コミット](https://github.com/Motoki0705/tennis-lab/commit/abda0e3b1efb6575ebbc18a7e90877e8b504baf2)・[子 issue の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7430101258)

**閾値は初回計測前の同コミットで固定しました。** 規則は「最小棄却での確定値と異なる具体値を取る合法な全試合経路が、追加棄却1グループ以内にあれば、その確定を保留する」です。`build_graph` 後に前向き・後ろ向きの DP で半径を求め、点項目とサーブ試行の投影に適用しました。

| モード | 無介入 M1 得点後 | 無介入 M2 勝者 A/B | 無介入 M3 終了原因 | C20 正しい点項目 | C20 誤った点項目 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unconstrained` | 28→13 / 47 | 34→8 / 47 | 25→25 / 46 | 7,812→5,730 | 167→11 |
| `match_complete` | 30→13 / 47 | 34→8 / 47 | 25→25 / 46 | 7,908→5,802 | 182→11 |

- **M4** は両モードで B5 0.1% が平均 −21.57ポイント、0.25% が −24.75ポイントでした。E4 の勝者保持は全 seed で0のままでした。
- **副指標**は両モードで無介入の誤確定0、正解包含47/47、連結経路ありでした。E4 の誤確定は点項目20→14、試行項目3→2。正解の包含と連結を欠く5条件が残りました。候補全条件の最大ピーク RSS は1,084,864 KiB、最大壁時計は29.374秒でした。
- **無介入の保留**は現行37点・141項目、新版38点・142項目でした。各項目に、棄却費用を0にすると別値の経路が同率になる観測グループがありました。train 内の根拠は点別一覧に記載し、表示範囲外の根拠は各モード21項目を件数で記録しました。

初回は出力検査とパス解決で停止しました。採点比較には固定起点の baseline と、承認後に成功した3ジョブの出力だけを使いました。単体テスト82件と pre-commit が通過しました。実行コマンド、条件別の差、半径分布、保留点の一覧を保存しました。 [実行証拠](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/E010-evidence.md)・[条件別結果と保留点](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/train-results.md)・[半径分布](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/radius-distributions.json)

`compare.json` の SHA-256 は `f41073106394fc4244f6a61de86adff1b848f5edf73cab5008b0fc1df996860b` です。 [全出力の SHA-256](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/sha256.txt)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}