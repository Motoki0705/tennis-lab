## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T191943Z_e1d14ae8c2ed_i3806-minimal-changes-train",
      "name": "i3806-minimal-changes-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 129.132,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_021 6 2 1 22 0.77\nvideo_000/clip_016 16 1 1 17 1.08\nvideo_000/clip_020 7 2 1 29 1.2\nvideo_000/clip_044 10 1 1 11 0.43\nvideo_000/clip_051 6 1 1 7 0.19\nvideo_000/clip_009 13 2 1 92 4.79\nvideo_000/clip_039 21 2 1 232 4.81\nvideo_000/clip_059 9 1 1 10 0.31\nvideo_000/clip_054 14 2 1 106 5.07\nvideo_000/clip_068 11 2 1 67 1.94\nvideo_000/clip_055 14 3 1 470 14.15\nvideo_000/clip_026 27 None 0 2001 125.89"
    }
  ]
}
