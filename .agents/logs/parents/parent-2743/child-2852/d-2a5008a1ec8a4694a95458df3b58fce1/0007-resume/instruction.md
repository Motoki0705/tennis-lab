## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T101455Z_09cc2f100380_i2852-d0-verify-node116",
      "name": "i2852-d0-verify-node116",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 209.651,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_063: 6 rotation events, 1 filled gaps\n[2026-11-29 19:16:49,336][__main__][INFO] - Wrote Blender bundle manifest [local path] 19:17:14,175][__main__][INFO] - Wrote Blender bundle manifest [local path] validation clips, 252 wraps, 12 physical jump candidates, 29 Blender fills and 9 figures verified.\n31b4b6a2d0b436e01b745245d0c088d0ac1bf17c4ad98d530483797b3fbf3360  episodes.json\n8b4a000614d0da8fbf027100f75567cd975b1e2921756a157c9a214ab7aedbea  per-clip.csv\n119b49eeac31061bfc5c98a6ff2d8fb98c0956fb12ab92f6ea407e6d18628e13  player-frames.npz\nbd6a82c9b90e6f2b164dea9d01c41b2b2be745ef0289fd5aa46148a06b05d320  windows.json\n診断表・固定manifest・8枚の4視点画像のSHA-256と、集計値が保存記録に一致。\nCPU再生成 128 rows: max vertex=4.6544155725e-06 m, RMS=6.44957017313e-07 m, max COCO17=0.000332472590584 m.\n#2823採点mask 33376 / 36380、D0と共通 31742、円周角差P95 0.00000099°\nVerified the D0 record at PR HEAD cb69967b979a768b15659d02ed6845cb4b9d7f5d against the pinned source replay."
    }
  ]
}
