## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T193644Z_765dc510f474_i3806-refinement-train",
      "name": "i3806-refinement-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 8.864,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_057 6 {'baseline': 1, 'merge_duplicates': 1, 'correct_kind': 1, 'correct_side': 1, 'certain_bounce': 1, 'terminal_tail': 1, 'combined': 1}\nvideo_000/clip_055 11 {'baseline': None, 'merge_duplicates': None, 'correct_kind': None, 'correct_side': None, 'certain_bounce': None, 'terminal_tail': None, 'combined': None}\nvideo_000/clip_058 14 {'baseline': 1, 'merge_duplicates': 1, 'correct_kind': 1, 'correct_side': 1, 'certain_bounce': 1, 'terminal_tail': 1, 'combined': 1}\nvideo_000/clip_054 18 {'baseline': None, 'merge_duplicates': None, 'correct_kind': None, 'correct_side': None, 'certain_bounce': None, 'terminal_tail': None, 'combined': None}\nvideo_000/clip_059 9 {'baseline': None, 'merge_duplicates': 1, 'correct_kind': None, 'correct_side': None, 'certain_bounce': None, 'terminal_tail': None, 'combined': 1}\nvideo_000/clip_060 9 {'baseline': 1, 'merge_duplicates': 1, 'correct_kind': 1, 'correct_side': 1, 'certain_bounce': 1, 'terminal_tail': 1, 'combined': 1}\nvideo_000/clip_065 5 {'baseline': -1, 'merge_duplicates': -1, 'correct_kind': -1, 'correct_side': -1, 'certain_bounce': -1, 'terminal_tail': -1, 'combined': -1}\nvideo_000/clip_061 9 {'baseline': -1, 'merge_duplicates': -1, 'correct_kind': -1, 'correct_side': -1, 'certain_bounce': -1, 'terminal_tail': -1, 'combined': -1}\nvideo_000/clip_062 8 {'baseline': 1, 'merge_duplicates': 1, 'correct_kind': 1, 'correct_side': 1, 'certain_bounce': 1, 'terminal_tail': 1, 'combined': 1}\nvideo_000/clip_067 7 {'baseline': None, 'merge_duplicates': None, 'correct_kind': None, 'correct_side': None, 'certain_bounce': None, 'terminal_tail': None, 'combined': None}\nvideo_000/clip_066 11 {'baseline': 1, 'merge_duplicates': 1, 'correct_kind': 1, 'correct_side': 1, 'certain_bounce': 1, 'terminal_tail': 1, 'combined': 1}\nvideo_000/clip_068 10 {'baseline': None, 'merge_duplicates': None, 'correct_kind': None, 'correct_side': None, 'certain_bounce': None, 'terminal_tail': None, 'combined': None}"
    }
  ]
}
