再開検証の初回準備は、checkpoint 8ファイルの Drive 照合後、受領票生成に jq の予約語 `end` を使っていたため終了値3で止まりました。この時点の GPU 投入は0件です。受領票生成を修正し、既存のファイルを再照合して受領票を確定しました。 [復旧記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7441632978)

同じ HEAD `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` で、更新1から更新5までの再開検証を LSF 3586（run `20261205T164821Z-c46e`）に投入しました。完了後、連続実行と loss・LoRA 重み・optimizer・scheduler・乱数状態を照合します。 [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T164759Z_a11061305c97_i3585-m2-a1-resume-receipt-fixed"]}}