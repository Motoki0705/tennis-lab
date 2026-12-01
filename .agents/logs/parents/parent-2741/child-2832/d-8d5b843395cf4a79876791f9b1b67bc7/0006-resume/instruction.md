## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T072955Z_f8ace7717f40_i2832-main-sync-offsets",
      "name": "i2832-main-sync-offsets",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 67.676,
      "log": "[local path]",
      "log_excerpt": "Verified and analyzed video_000/clip_032\nVerified and analyzed video_000/clip_033\nVerified and analyzed video_000/clip_045\nVerified and analyzed video_000/clip_047\nVerified and analyzed video_000/clip_063\nelapsed=67.20s peak_rss=1015404kB exit=0\nca17922523c9e2f20d045fba4cc3faba42b9b5197ab16c7268e8868d663e070a  knowledge/runs/run-i2741-meiji-ball-evidence/diagnose_reference_offsets.py\n32e76d238b045128432dd361b2c35a732ec41571c12684a2683992446bb4b9a2  knowledge/runs/run-i2741-meiji-ball-evidence/diagnose_evidence.py\n8eaf6edeb87366a03acce13b190b4b1dada2b163ec8979ee273b2e21711f9af9  knowledge/runs/run-i2741-meiji-ball-evidence/val-reference-offsets.json\n50e6a848ee71e15dd7a3153f471b53aeda35d371b37fce9da4887de1d2c9c11e  knowledge/runs/run-i2741-meiji-ball-evidence/val-candidate-diagnostics.json\nGenerated JSON [local path] OK"
    }
  ]
}
