## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T104940Z_246aac2a6a0a_i3476-tensorrt-locked-dependencies",
      "name": "i3476-tensorrt-locked-dependencies",
      "state": "failed",
      "exit_code": 143,
      "duration_seconds": 9791.766,
      "log": "[local path]",
      "log_excerpt": "Downloading nvidia-cudnn-cu13 (495.1MiB)\nDownloading nvidia-cudnn-cu13 (495.1MiB)\nDownloading torch (514.2MiB)\n Downloaded nvidia-cudnn-cu13\nDownloading onnxruntime-gpu (235.2MiB)\n Downloaded torch\nDownloading nvidia-cublas (386.1MiB)\n Downloaded onnxruntime-gpu\nDownloading nvidia-cublas (386.1MiB)\nDownloading nvidia-cublas (386.1MiB)\nDownloading nvidia-cublas (386.1MiB)\n Downloaded nvidia-cublas"
    },
    {
      "job_id": "20261212T104941Z_5e5b8bb64ed1_i3476-tensorrt-regressions",
      "name": "i3476-tensorrt-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 0.106,
      "log": "[local path]",
      "log_excerpt": "local_jobs: resource admission failed: the pytest worker estimate exceeds the requested resources (memory_mib: 0 reserved + 9216 requested > 6144 limit)"
    }
  ]
}
