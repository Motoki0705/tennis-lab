設計変更を `84677b837695c9736368d3b64c412a8220a819ac` に固定し、固定testを除く65本でB0×S1・R1×S1・R2×S1のCPU計測を開始しました。S軸は同じ65本で、新規欠測と新規12 m/s棄却がともに0の条件を対象に、全員mesh有効時刻、全員root有効時刻、残差作業量の順で選びます。[設計と再現手順](https://github.com/Motoki0705/tennis-lab/blob/c6798e91b3a301b2a5e62bd460e028816eb42320/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md)

固定testの実行拒否と、B0対照の照合が有効行の差を検出することを確認しました。既存テスト40件と静的検査が通過しました。CPU上限は、既存の8時間枠から計測済みの診断とphase 1のCPU時間を差し引いた15,135秒です。

ブランチは `codex/parent-2742-issue-2859-primary`、実行HEADは `c6798e91b3a301b2a5e62bd460e028816eb42320` です。ジョブ完了後に集計と比較動画を作成し、参照headingの採点は #2874 のマージ後に進めます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T070429Z_2289acec0bf4_placement-s1-orientation"]}}