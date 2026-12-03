Major 6件を修正し、[PR #3376](https://github.com/Motoki0705/tennis-lab/pull/3376) に push しました。完全な HEAD は `f0e310a95da90ca2259ff197cac013b346877e83` です。

点の対応と値が全経路で一致した場合に確定し、冒頭欠測時は試行番号を保留するようにしました。同じクリップ内の欠測得点を候補に加え、同じ接触・ロスター区間の観測は一度だけ計上します。回帰テスト5件を追加し、test の参照だけを変えても開発出力が一致することを確認しました。

| 主条件の指標 | 初回 | 修正後 |
|---|---:|---:|
| 勝者エンドの正しい確定 | 46/69 | 46/69 |
| 得点後の単一解の正解 | 5/69 | 5/69 |
| 得点後の正解包含 | 69/69 | 69/69 |
| ゲーム終了の照合 | 8/9 | 8/9 |
| 誤確定 | 0件 | 0件 |
| 規則のみの対照に対する候補数比の中央値 | 0.61% | 0.70% |

同じ6設定で train・val を再評価し、`78d885b9c7b4e7dddd285b1484d1919fca21004d` で設定を固定してから2回目の test を採点しました。val の新規確定は1件で、事前基準の2件に届かず採用見送りです。初回の数値に基づく人間の例外採用と、2回目の採点に至った経緯を記録しました。[評価・採否・再現手順](https://github.com/Motoki0705/tennis-lab/blob/f0e310a95da90ca2259ff197cac013b346877e83/knowledge/runs/run-i3353-match-sequence/README.md)

関連テスト204件、push 前の規約テスト287件、pre-commit が通過しました。knowledge は854ノードでエラー・警告とも0件です。共有 Drive から固定 JSON 7本を再取得し、集計3ファイルをバイト一致で復元しました。

CI と Knowledge library は実行中です。ラベル付けワークフローは修正前の HEAD と同じ起動失敗を記録しています。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47051583223) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47051583152) · [ラベル付け](https://github.com/Motoki0705/tennis-lab/actions/runs/47051579179)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}