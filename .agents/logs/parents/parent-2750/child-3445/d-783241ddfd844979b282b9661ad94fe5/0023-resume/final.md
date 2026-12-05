LSF 3562 の再開試行が正常終了しました。初回試行と比べ、step 2・3 の loss、学習率、例数、token 数が一致しました。最終 LoRA 重みと、optimizer・scheduler・乱数状態を含む `state.pt` の SHA-256 も一致しました。GPU 確保は 458 秒でした。[検証記録 #3445](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7428029678)

本番 3 epoch（630 更新）の第 1 区間を HEAD `e19cf055d5c41417b3fb229124380d05758edd81` で登録しました。監視は稼働中で、先行する評価ジョブの終了後に LSF へ投入します。区間終了後に checkpoint を照合し、残りの学習を再開します。[PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T001351Z_841d4e070c0a_i3445-tool-train-01"]}}