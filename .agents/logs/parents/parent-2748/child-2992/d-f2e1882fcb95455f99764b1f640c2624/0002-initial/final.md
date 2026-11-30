#2992 の今回分は完了しました。候補の事前登録、v5 のボール3Dを差し替える評価の実装、C6 の保存済み出力を使った CPU 検証を push しました。GPU 使用は **0秒** です。

事前登録には、スコア閾値 0.35・0.20 と既存ゲート、2視点解と再投影上限 30・40 px、最大3・6フレームの短欠測補完、固定 #2542 Refiner の座標補正・短欠測補完を記しました。採用は train+val の終了原因と得点チームの正解数の合計で決め、誤確定率は注釈ボール基準の +10 パーセントポイント以内とします。同点では着地までの実観測の連続率とサーブ試行の照合数を優先します。 [事前登録コミット](https://github.com/Motoki0705/tennis-lab/commit/7814737a0f63fcea271df70b57f77ba6cb112847)

150〜450秒の train 10本・val 1本で、選手・S3・試合設定を固定して C3 の規則を再生しました。注釈ボール条件の点数とサーブ試行数は、11本すべてで C3 の保存結果と一致しました。 [再生結果と入力のハッシュ](https://github.com/Motoki0705/tennis-lab/blob/96402b92a3424e64caa5f8a5468805e6bb382737/knowledge/runs/run-i2992-auto-ball-coverage/README.md)

| ボール | 3D再現率 | 着地 / 返球まで全フレーム実観測 | サーブ試行照合 | サーブ結果 判定/正解/誤確定 | 終了原因 判定/正解/誤確定 | 得点チーム 判定/正解/誤確定 |
|---|---:|---:|---:|---:|---:|---:|
| v5 注釈 | 7,676/7,676 | 12/12・11/11 | 13/14 | 13/11/1 | 7/5/0 | 7/7/0 |
| C6 検出器 | 3,318/7,676（43.2%） | 0/12・0/11 | 5/14 | 0/0/0 | 0/0/0 | 0/0/0 |

C6 検出器の位置誤差は、照合できたフレームで中央値 **0.199 m**、p90 **0.719 m** でした。C6 の保存成果物に閾値前の最大8候補の座標・スコア・有効マスクがあることも確認し、閾値とゲートを CPU で再適用する設計を記録しました。 [候補の保存と再生の設計](https://github.com/Motoki0705/tennis-lab/blob/96402b92a3424e64caa5f8a5468805e6bb382737/knowledge/runs/run-i2992-auto-ball-coverage/candidate-evidence.md)

- **受入条件の残り** — train 47本・val 11本の入力照合まで完了しました。候補比較・採用、test の1回評価、採用後の窓の再評価と全長の見積もりは、親から C6 修正の取り込み連絡を受けてから進めます。
- **検証** — 単体151件、PostgreSQL結合2件、境界検査48件が成功しました。Ruff・mypy・knowledge 検証も通り、push 済みの版で再生集計が一致しました。PR は未作成で、両 branch の CI は実行中です。 [実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46413484676) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46413489901)
- **実装 HEAD** `f3a9ce5ca5477494b236d74b2f4f808d71eb7867` [codex/parent-2748-issue-2992-primary](https://github.com/Motoki0705/tennis-lab/commit/f3a9ce5ca5477494b236d74b2f4f808d71eb7867)
- **記録 HEAD** `96402b92a3424e64caa5f8a5468805e6bb382737` [codex/parent-2748-issue-2992-record](https://github.com/Motoki0705/tennis-lab/commit/96402b92a3424e64caa5f8a5468805e6bb382737)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}