## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T003745Z_ba3806b7f0ea_meiji-v5-review-round1",
      "name": "meiji-v5-review-round1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2131.471,
      "log": "[local path]",
      "log_excerpt": "v5 readback wall=102.77 s peak_rss=2163280 KiB\n{\n  \"status\": \"published\",\n  \"output\": \"data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5\",\n  \"previous_release\": \"data/tennis_multiview/processed/meiji_4cam/benchmarks/.multiview-v5-before-p2786-round1\",\n  \"manifest.json\": \"50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7\",\n  \"SHA256SUMS\": \"d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b\"\n}\n8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c  data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4/manifest.json\n06a1ba201881cfe8cf873e721adc07d5367c0ae9e3893aaaf0570d098648eaae  data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4/SHA256SUMS\n50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7  data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/manifest.json\nd9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b  data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5/SHA256SUMS"
    }
  ]
}
