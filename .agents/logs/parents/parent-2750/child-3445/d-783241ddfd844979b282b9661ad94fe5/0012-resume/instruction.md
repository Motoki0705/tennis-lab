## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T053332Z_438e4df4f9a2_i3445-bf16-mb2",
      "name": "i3445-bf16-mb2",
      "state": "failed",
      "exit_code": 75,
      "duration_seconds": 7203.049,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T05:33:33+00:00 WAIT own jobs [3512 RUN gpu tl-20261204T050507Z-73bb; 3513 PEND gpu tl-20261204T050659Z-86e6; 3514 PEND gpu tl-20261204T051122Z-6c85; ] other GPU jobs []\n2026-12-04T05:41:05+00:00 WAIT own jobs [3514 RUN gpu tl-20261204T051122Z-6c85; 3513 PEND gpu tl-20261204T050659Z-86e6; ] other GPU jobs []\n2026-12-04T05:49:29+00:00 WAIT own jobs [3514 RUN gpu tl-20261204T051122Z-6c85; 3513 PEND gpu tl-20261204T050659Z-86e6; 3515 PEND gpu tl-20261204T054511Z-c844; ] other GPU jobs []\n2026-12-04T06:27:06+00:00 WAIT own jobs [3513 RUN gpu tl-20261204T050659Z-86e6; 3515 PEND gpu tl-20261204T054511Z-c844; ] other GPU jobs []\nNo eligible GPU opening within two hours"
    }
  ]
}
