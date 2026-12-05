A1 の速度計測は LSF 3585 で完了し、9構成の実測と1構成の CUDA OOM を記録しました。最速は **BF16・FlashAttention 2・micro-batch 2・勾配 checkpointing 無効**で、実効バッチ16、11.73秒／更新、4,337.91 token／秒、ピーク予約 VRAM 78,690 MiB でした。A100 の確保は1,557秒で、成果物60ファイルを Drive とバイト照合しました。 [全構成の実測と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7441520277)

採用構成の更新1と更新5の checkpoint を Drive に保存しました。独立ジョブで読み戻しを照合してから更新1から再開し、連続実行と loss・LoRA 重み・optimizer・scheduler・乱数状態を比較します。実行 HEAD は `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` です。 [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T164122Z_e7a2a1770df6_i3585-m2-a1-resume-smoke"]}}