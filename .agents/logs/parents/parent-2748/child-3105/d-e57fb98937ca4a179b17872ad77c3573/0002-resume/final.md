[#3399](https://github.com/Motoki0705/tennis-lab/pull/3399) に事前登録の確定版を提出しました。ノードは **185**、記録ブランチは `codex/parent-2748-issue-3105-record`、HEAD は `1e6c1e7f0c79f8ac0d010adddb44696d6cefb611` です。 [事前登録](https://github.com/Motoki0705/tennis-lab/blob/1e6c1e7f0c79f8ac0d010adddb44696d6cefb611/knowledge/runs/run-i3105-error-propagation-prereg/preregistration.md)

| 対象 | 許容誤差 | 必要coverage | 誤確定率の上限 |
| --- | --- | --- | --- |
| ポイントの結果 | 1点 | 勝者の95% | 勝者の1% |
| ショット | 5打／セル | 95% | 記述のみ |
| 着地 | 分母20以上で5 pp | 着地深さの90% | 独立採点がそろうまで記述のみ |
| サービス・リターン・スコアの比率 | 確定分母20以上で10 pp | 算出可能セルの95% | 得点後スコアの1% |

無介入の対照を基準に相対coverageと誤確定率を比較し、絶対値も併記します。合意のない指標は記述評価とします。 [人間の判断](https://github.com/Motoki0705/tennis-lab/issues/2755#issuecomment-7371956869)

**E対照**は、接触仮説の元時刻から±2フレーム以内で同種のV3観測支持を探します。近い順、等距離なら早い時刻を優先し、同じ根拠は一度だけ割り当てます。支持がなければ保留し、対照の確定数とF1を報告します。

**本測定**は7軸を各4水準、seed 42・43・44で比較します。B1は1〜10 px、B2・B5は0.1〜1%、B4は0.01〜0.10 m、E1は1〜10%、E2は5〜30%、E4は±1・2・3・5フレームです。train 47本・val 11本で90条件を比較し、水準を固定した後に最大48条件を全69本で再生してtest 11本を一巡だけ採点します。C17からの換算はCPU約2.16時間、DB約1.9 GiB相当。計画上限はCPU壁時計3時間・専用DB 4 GiBで、追加GPUは0時間です。

knowledge検査は856ノードでエラー・警告0件、push前の規約テストは65件通過しました。今回の差分は文書のみで、本測定とE対照の実装は後続の子Issueの範囲です。 [実行中のKnowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47068246774)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}