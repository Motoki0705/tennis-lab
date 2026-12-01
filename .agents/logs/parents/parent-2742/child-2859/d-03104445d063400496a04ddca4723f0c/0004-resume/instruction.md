## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T070429Z_2289acec0bf4_placement-s1-orientation",
      "name": "placement-s1-orientation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2958.426,
      "log": "[local path]",
      "log_excerpt": "clip_066 R1 replay 22.5 CPU s\nclip_066 R2 replay 22.5 CPU s\nclip_066: B0×S1 matches phase 1 S1\nclip_067 B0 replay 16.6 CPU s\nclip_068 B0 replay 20.3 CPU s\nclip_067 R1 replay 19.9 CPU s\nclip_068 R1 replay 34.0 CPU s\nclip_067 R2 replay 22.0 CPU s\nclip_067: B0×S1 matches phase 1 S1\nclip_068 R2 replay 37.2 CPU s\nclip_068: B0×S1 matches phase 1 S1\nRecorded 65 clips × 3 conditions and verified the S1 controls"
    }
  ]
}
