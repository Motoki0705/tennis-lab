S1本番を **2 texel相当**で共有GPUキューに登録しました。AO bake・結合6件、材質分解5件、32視点QA 1件、256枚ずつの生成4件です。生成はQA合格receipt、レポート、PBR対照画像のハッシュが一致した場合にだけ開始します。

凍結済みの編集1,024 IDとprimaryの公開入口をCPUで照合し、対象テスト18件が通過しました。生成完了後は `pool/appearance/S1/variant.json` とQA付き公開receiptを作成し、下流学習の入口を検証します。 [本番手順](https://github.com/Motoki0705/tennis-lab/blob/2f3f809c5f38e4faacdcc7d92b3f7c419292c457/knowledge/runs/run-court-weather-sun-gsir/README.md)

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) の公開HEAD `3ead3839ab006cf91b9f7389dc03d8a82badfbb2` に直射v2の結果があり、PR本文に本番登録を追記しました。GPU投入時のHEADは `2d299c82c8d027611461257b5574ac062e6a84e1`、公開処理を含むローカルHEADは `2f3f809c5f38e4faacdcc7d92b3f7c419292c457` です。直射v2までの累計は1.506 GPU時間です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203600342316879587_2026-12-04T15-54-17-683120412Z_1134109_i2710-gsir-appearance-render-0768.job"]}}