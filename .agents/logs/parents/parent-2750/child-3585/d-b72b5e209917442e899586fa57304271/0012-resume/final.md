M2 の A0 は、非思考・思考ともに val 848件の評価と厳格再採点を完了しました。全件で入力・質問文・教師ラベルが一致しています。

| 条件 | 大分類精度 | 詳細分類精度 | 形式エラー | ラベル違反 | 棄却 | A100 確保 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 非思考 | 16.91% | 5.51% | 0 | 582 | 6 | 405秒 |
| 思考 | 12.50% | 4.04% | 0 | 556 | 89 | 3,872秒 |

思考の打ち切りは0件で、起動時の KV 容量は必要な1,769,472 tokenに対して2,063,833 tokenでした。SSH の一括回収がタイムアウトしたため、サーバー上で再採点し、Drive の成果物と終端記録をバイト照合しました。 [由来別指標と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7440402626)

同じ HEAD `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` で、A1 の train 3,349件の入力準備を CPU LSF 3583 に投入しました。準備済み manifest を照合してから、GPU の学習速度計測へ進みます。 [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T152356Z_efefb2eeacb3_i3585-m2-a1-prepare-train"]}}