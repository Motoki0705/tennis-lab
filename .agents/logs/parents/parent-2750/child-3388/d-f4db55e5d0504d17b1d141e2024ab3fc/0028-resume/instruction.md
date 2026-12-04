## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T013955Z_5c3c725fc814_eval-3388-watch-m4-parity",
      "name": "eval-3388-watch-m4-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3611.272,
      "log": "[local path]",
      "log_excerpt": "985504142399, \"visual_tokens\": 145200}, \"runtime\": {\"chunked_prefill\": true, \"cuda_graph_mode\": \"FULL_AND_PIECEWISE\", \"frame_decode_workers\": 4, \"max_num_batched_tokens\": 8192, \"max_num_seqs\": 4, \"mtp_tokens\": null, \"prefix_caching\": true, \"visible_cpus\": 40}, \"wall_generated_tokens_per_second\": 5.2255545213258925, \"wall_samples_per_second\": 0.05769113151023928, \"wall_seconds\": 1109.3559499459807}\n70714922532222, \"visual_tokens\": 145200}, \"runtime\": {\"chunked_prefill\": true, \"cuda_graph_mode\": \"FULL_AND_PIECEWISE\", \"frame_decode_workers\": 8, \"max_num_batched_tokens\": 8192, \"max_num_seqs\": 8, \"mtp_tokens\": null, \"prefix_caching\": true, \"visible_cpus\": 40}, \"wall_generated_tokens_per_second\": 6.977492473126106, \"wall_samples_per_second\": 0.07152963611726265, \"wall_seconds\": 894.7340357649955}\n5734256452717, \"visual_tokens\": 145200}, \"runtime\": {\"chunked_prefill\": true, \"cuda_graph_mode\": \"FULL_AND_PIECEWISE\", \"frame_decode_workers\": 8, \"max_num_batched_tokens\": 16384, \"max_num_seqs\": 8, \"mtp_tokens\": null, \"prefix_caching\": true, \"visible_cpus\": 40}, \"wall_generated_tokens_per_second\": 9.175577854770959, \"wall_samples_per_second\": 0.10205717460989597, \"wall_seconds\": 627.0994689460495}\n8083100363966591, \"visual_tokens\": 145200}, \"runtime\": {\"chunked_prefill\": true, \"cuda_graph_mode\": \"FULL_AND_PIECEWISE\", \"frame_decode_workers\": 8, \"max_num_batched_tokens\": 16384, \"max_num_seqs\": 8, \"mtp_tokens\": 1, \"prefix_caching\": true, \"visible_cpus\": 40}, \"wall_generated_tokens_per_second\": 9.217742059831817, \"wall_samples_per_second\": 0.09858547657574135, \"wall_seconds\": 649.1828433859628}"
    }
  ]
}
