## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T205401Z_568c7741b872_i3021-stage-diagnosis-v1",
      "name": "i3021-stage-diagnosis-v1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 311.832,
      "log": "[local path]",
      "log_excerpt": "Verified video_000/chunk_1319666 with 253 reference frames\nVerified video_000/chunk_1379666 with 139 reference frames\nVerified video_000/chunk_1439666 with 292 reference frames\nVerified video_000/chunk_1499666 with 138 reference frames\nVerified video_000/chunk_1559666 with 131 reference frames\nVerified video_000/chunk_1619666 with 351 reference frames\nVerified video_000/chunk_1679666 with 210 reference frames\nVerified video_000/chunk_1739666 with 153 reference frames\nVerified video_000/chunk_1799666 with 76 reference frames\nVerified video_000/chunk_1859666 with 306 reference frames\nVerified video_000/chunk_1919666 with 20 reference frames\nWrote [local path] with dominant loss acceptance_2d"
    }
  ]
}
