## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T113838Z_302e4de5e65d_i3445-meiji-tool-text-final",
      "name": "i3445-meiji-tool-text-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 191.941,
      "log": "[local path]",
      "log_excerpt": "CPU LSF job 3541: RUN\n2f32cfba1f8f1dbf1b498a9337516a90\", \"receipt_sha256\": \"c2e0620bd77470c70afe08658e9b3e71eab25d12dc08d3c561b581e2f3f58010\", \"receipt_source\": \"drive\", \"state\": \"verified\", \"supervised_tokens\": 172329, \"text_bytes\": 315583640, \"tokens\": 9829209, \"vision_manifest_sha256\": \"b17a693b35a1acc2344238709201cbf51a9241faf852db9d38eaee58a7742789\", \"visual_tokens\": 7819900, \"vllm\": \"0.34.0\", \"xgrammar\": \"0.2.8\"}"
    }
  ]
}
