M5 の思考・tool call は val 848件を完了しました。LSF 3569 の正常終了と Drive の SHA-256 を照合し、M4 と同じ候補・入力・教師・seed で厳格に再採点しました。

| 全848件 | M4 | M5 |
| --- | ---: | ---: |
| 大分類精度 | 40.32% | 46.94% |
| 詳細分類精度 | 18.01% | 23.90% |
| ラベル違反 | 83 | 67 |
| 棄却 | 147 | 50 |
| GPU時間 | 3.49 | 5.58 |

M5 の形式エラー、生成上限到達、プリエンプションはいずれも0件でした。先行試行を含む M5 の GPU 使用は計9.66時間です。

由来別の指標、run・group ノード、再採点手順を `e16f4d342be0c92045f1814a7f92fa91a7fb3f4c` にコミットしました。関連 pytest は86件通過・11件スキップ、pre-commit は通過し、knowledge 検証で番号衝突は0件でした。push 前の規約テストを実行中です。 [PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T071300Z_8d17aca418df_m5-3478-val848-prepush"]}}