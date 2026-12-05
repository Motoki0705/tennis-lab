CPU LSF 3588 で、学習成果物40ファイルが Drive と一致することを確認しました。各 epoch 末の LoRA checkpoint を BF16 重みに統合し、3件のモデル資産 SHA-256 を固定しました。[照合記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7444229784)

A100 排他 LSF 3589（`20261205T194141Z-46e1`）に、各 checkpoint の val 848件評価を投入しました。A0 非思考と同じ `submit_contact`、temperature 0、同時24件の設定です。完了後に厳格に再採点し、全体の詳細分類精度で checkpoint を選びます。実行 HEAD は `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` です。[PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T194140Z_d53f98142be2_i3585-m2-a1-val-epochs"]}}