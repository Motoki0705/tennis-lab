`codex/parent-3491-issue-3523-primary` の `0152fe5f316210878b906891e24a142c06e2864c` に、E012 の4規則を明示指定で適用する全試合 DP・評価・統計 ingest を実装しました。単体158件、PostgreSQL 結合22件、pre-commit が通過しました。従来規則での C21 統計も再生成できました。

実データ検証で見つかった問題に対し、修正差分を用意しました。

- C18・C23 の従来出力には、空の接触時刻欄が2つ増えていました。この2欄を除いた SHA-256 は両方とも固定記録と一致しました。従来の出力形式を保ち、規約テストで指摘された定数の再公開も解消する差分です。[互換性の修正差分](https://github.com/Motoki0705/tennis-lab/blob/0152fe5f316210878b906891e24a142c06e2864c/outputs/e012-adoption/fixed-records-compatibility.patch)
- 新しい C21 経路では、補正後の終端時刻と元イベントのフレームのずれで S4 が停止しました。統計側の点・試行を元イベントのフレームに結び付け、補正時刻を DP の根拠に保持する差分です。[C21 の修正差分](https://github.com/Motoki0705/tennis-lab/blob/0152fe5f316210878b906891e24a142c06e2864c/outputs/e012-adoption/c21-source-frames.patch)

現在は、固定したコミットで E012 の両モード・全14条件を照合中です。結果を受け取ったターンで修正を適用し、再検証と統計の点別比較を経て ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T050100Z_ec77f28a3a0f_i3523-e012-parity"]}}