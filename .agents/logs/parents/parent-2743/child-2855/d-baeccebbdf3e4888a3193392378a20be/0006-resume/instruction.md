## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T093300Z_d591e384d2a3_i2855-val-review-video",
      "name": "i2855-val-review-video",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 212.236,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_023: verified setup 26.74 s\n02-023-p6-turn.mp4: 80 frames, render 22.38 s, decode 0.25 s\n03-023-p4-heading-improves.mp4: 65 frames, render 16.23 s, decode 0.26 s\n04-023-p4-heading-worsens.mp4: 65 frames, render 16.72 s, decode 0.20 s\nvideo_000/clip_012: verified setup 14.66 s\n05-012-p3-fast-change.mp4: 67 frames, render 18.00 s, decode 0.21 s\n06-012-p3-spread-change.mp4: 71 frames, render 18.11 s, decode 0.21 s\nvideo_000/clip_022: verified setup 12.66 s\n07-022-p20-reappearance.mp4: 63 frames, render 10.58 s, decode 0.18 s\nvideo_000/clip_024: verified setup 3.64 s\n08-024-p1-blender-pc2.mp4: 63 frames, render 16.98 s, decode 0.22 s\nVerified 8 windows and the combined 544 frames at 60000/1001 FPS in 204.32 s"
    }
  ]
}
