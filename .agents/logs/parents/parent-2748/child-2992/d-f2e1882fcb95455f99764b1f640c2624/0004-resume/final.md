全長33チャンク・116,711フレームの CPU 書き出しが **3時間32分25秒**で完了しました。映像の入力ハッシュ、同期値、i935 の重みを照合し、共有 GPU キューの **half 枠でボール検出が開始**したことを確認しました。閾値前の候補は最大8件保存します。

出力先は `outputs/i2992-full-chunk-ball-v1`、実装 HEAD は [`d77c27dda1d9fc59a244a57e3792d6924fe8b59a`](https://github.com/Motoki0705/tennis-lab/commit/d77c27dda1d9fc59a244a57e3792d6924fe8b59a) です。検出完了後に train 47本・val 11本の候補比較へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203946680664064766_2026-11-30T15-41-59-335935233Z_106824_i2992-full-chunk-ball-v1.job"]}}