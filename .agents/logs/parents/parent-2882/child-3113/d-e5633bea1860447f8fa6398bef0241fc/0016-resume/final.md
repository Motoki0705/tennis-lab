HEAD `73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02` で HMR2・GVHMR の再計算が69本すべて完了しました。T2 追跡・身体入力・代表視点の参照は準備時と全件一致しました。HMR2 は1,317.55秒、GVHMR は302.85秒、ピーク VRAM は1.79 GiBでした。

CPU 配置、作業 store での組立・再実行、`match_default` の照合、全69本の品質監査を一つのローカルジョブに登録しました。ジョブ末尾の証拠集計は、manifest の `train`・`val`・`test` を個別に数えるよう修正しました。完了結果を確認してから PR #3156 に push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T060626Z_d075f6f7690e_i3113-round1-release-verify-audit"]}}