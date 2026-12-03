LSF `3450` は、学習コマンドの19分上限に達し、Drive と `bhist` の両方で終了値 `124` を確認しました。LSF 実行は23分47秒でした。最後の `last.ckpt` は **step `3316`** で、Drive とサーバーの保存実体が一致しました。実測の4.31〜4.41 it/sでは、当初の6エポックは更新だけで約38分かかる設定でした。 [終端状態と checkpoint の照合](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7337331033)

復旧訓練は合成2＋実画像6の batch 8、1,105更新[local path]、3エポックに変更しました。LSF `3451`（run `20261202T064355Z-f556`）は `running` です。2回目の checkpoint の Drive 照合後に、専用ルートの `runs/`・`data/` と当該ジョブの一時ディレクトリを元の位置から移します。LSF の失敗と終了時の step を記録してから移した内容を削除する処理を、ローカル1 CPU枠・256 MiBで起動しました。 [復旧訓練の投入記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7337530803)

結果を受けて環境を再確認し、照合済み checkpoint から `--resume-of` で再開します。VPN 切断試験は、その復旧が完了してから人間の都合に合わせます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T065149Z_b4ec102ed188_meiji-ia-3093-drill-remove","20261202T064153Z_d0c561666cbd_meiji-ia-3093-timeout-artifacts"]}}