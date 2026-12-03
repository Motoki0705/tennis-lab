#3093 の学習設定を確定し、WSL の CPU dry run で実データ1バッチの更新を確認しました。終了値は `0` です。B00 と TennisCourtDetector-v1 を混合し、凍結 ViT-B/16 で KP14 を6エポック学習します。`last.ckpt` は毎エポック Drive に保存します。 [設定と検証結果](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7318980673)

main の `4001a1ec8bf45e0c5a5e5d440931a64668f204ef` で、専用ルート `[local path]` の bootstrap を LSF CPU ジョブ `3446` に投入しました。最終確認時は `RUN` です。完了と環境の照合結果を受けて GPU ジョブを投入し、Drive で `running` と heartbeat を確認してから VPN 切断を親へ依頼します。

現行の ArtifactStore は `moveto` で転送直後の一時ファイルが見えない場合に再試行します。実機では再試行ログと保存失敗の両方を確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T171402Z_bfa108888ff1_meiji-ia-3093-bootstrap-3446"]}}