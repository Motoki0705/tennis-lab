初回の本番評価出力は、照合スクリプトの計測欄の扱いを直した結果、train・val・test の両モード・全14条件で保存済み E012 と SHA-256 が一致しました。[照合結果](https://github.com/Motoki0705/tennis-lab/blob/3033c30636b434485ec6be29054f9d9dcd16c2ea/outputs/e012-adoption/verification-0152fe5f3/parity.json)

従来の出力形式を保ち、C21 の点・試行を元イベントのフレームに結び付ける修正を `3033c30636b434485ec6be29054f9d9dcd16c2ea` にコミットしました。この HEAD で単体158件、PostgreSQL 結合23件、pre-commit が通過しました。

最終 HEAD の E012 照合、固定記録の確認、C21 の新旧統計生成、push 前の規約テストを起動しました。結果受領後に点ごとの差を集計し、PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T051437Z_cb3f662aafb2_i3523-final-e012-parity","20261205T051437Z_89da0487b7c8_i3523-final-c21-bounded","20261205T051437Z_fb8841548171_i3523-final-c21-legacy","20261205T051437Z_637f01f30257_i3523-final-fixed-records","20261205T051437Z_f4bfe2be25f5_i3523-final-c23-control","20261205T051437Z_9301534adbf2_i3523-final-prepush"]}}