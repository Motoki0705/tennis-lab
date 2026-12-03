## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T062707Z_a6651180628a_c17-major-correction",
      "name": "c17-major-correction",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2538.492,
      "log": "[local path]",
      "log_excerpt": "E4-1-s42 committed both DB scopes and C5 comparisons in 23.94 s\nE4-1-s43 committed both DB scopes and C5 comparisons in 23.32 s\nE4-5-s42 committed both DB scopes and C5 comparisons in 18.76 s\nE4-5-s43 committed both DB scopes and C5 comparisons in 18.97 s\nScored 68 stored scopes on 58 clips\nC14 known causes by source: {'ai_draft': 47, 'human_corrected': 1}\nSame observations on 58 clips and identical evidence for 164 shared contacts\noracle_clip B-only winner holds: {'unknown_contact': 28, 'serve_not_observed': 1, 'intercepted_before_bounce': 1}\noracle_clip B selection reproduced: 30\nobserved B-only winner holds: {'unknown_contact': 29, 'serve_not_observed': 1, 'intercepted_before_bounce': 1}\nobserved B selection reproduced: 31\n19 B cases unchanged: all observation and rule-stream hashes, C5 cells, comparisons and counts; both boundaries' scoring unchanged"
    }
  ]
}
