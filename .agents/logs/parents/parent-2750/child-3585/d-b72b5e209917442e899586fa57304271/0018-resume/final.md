M2 A1 の本番学習は LSF 3587 で完了しました。train 3,349 件を 3 epoch、計630更新し、入力29,487,627 token、監督516,987 tokenを処理しました。本番区間の A100 確保は8,200秒、ピーク VRAM は80,829 MiBでした。各 epoch 末の checkpoint manifest 3件と終端記録は、Drive とサーバーでバイト一致しました。[学習結果・loss・SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7444022248)

CPU LSF 3588 で保存ファイル全体の再照合と、3件の checkpoint の BF16 統合を開始しました。完了後、各 checkpoint を A0 非思考と同じ条件で val 848 件に評価し、詳細分類精度で選びます。実行 HEAD は `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` です。[PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T192753Z_2043d6ab5110_i3585-m2-a1-merge-epochs"]}}