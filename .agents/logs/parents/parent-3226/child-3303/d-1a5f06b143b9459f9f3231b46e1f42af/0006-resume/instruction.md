## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T142537Z_a6d0e9b50774_i3303-one-thread-control",
      "name": "i3303-one-thread-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2327.063,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_041 1 partition, 1 thread {'initial_rss_bytes': 888041472, 'peak_rss_bytes': 895172608, 'rss_sampling_seconds': 0.05, 'wall_seconds': 225.94974909399753, 'started': 180569.368303487, 'finished': 180795.318052581, 'owner_cpu_seconds': 253.765832283, 'children_cpu_seconds': 0.0, 'working_peak_bytes': 27397512, 'cpu_seconds': 253.765832283}\nvideo_000/clip_007 1 partition, 1 thread {'initial_rss_bytes': 892858368, 'peak_rss_bytes': 892874752, 'rss_sampling_seconds': 0.05, 'wall_seconds': 113.29392707700026, 'started': 180718.803580564, 'finished': 180832.097507641, 'owner_cpu_seconds': 126.65461437600001, 'children_cpu_seconds': 0.0, 'working_peak_bytes': 14067112, 'cpu_seconds': 126.65461437600001}\nvideo_000/clip_027 1 partition, 1 thread {'initial_rss_bytes': 895180800, 'peak_rss_bytes': 895193088, 'rss_sampling_seconds': 0.05, 'wall_seconds': 65.40071348598576, 'started': 180795.332450529, 'finished': 180860.733164015, 'owner_cpu_seconds': 73.41714000400003, 'children_cpu_seconds': 0.0, 'working_peak_bytes': 8243832, 'cpu_seconds': 73.41714000400003}\nvideo_000/clip_037 1 partition, 1 thread {'initial_rss_bytes': 894251008, 'peak_rss_bytes': 894267392, 'rss_sampling_seconds': 0.05, 'wall_seconds': 81.97492165700532, 'started': 180789.645640689, 'finished': 180871.620562346, 'owner_cpu_seconds': 92.113029582, 'children_cpu_seconds': 0.0, 'working_peak_bytes': 10243392, 'cpu_seconds': 92.113029582}\nvideo_000/clip_035 1 partition, 1 thread {'initial_rss_bytes': 892473344, 'peak_rss_bytes': 907706368, 'rss_sampling_seconds': 0.05, 'wall_seconds': 515.6319747529924, 'started': 180569.494591713, 'finished': 181085.126566466, 'owner_cpu_seconds': 581.268342933, 'children_cpu_seconds': 0.0, 'working_peak_bytes': 73948672, 'cpu_seconds': 581.268342933}\nfour-worker group {'initial_rss_bytes': 945209344, 'peak_rss_bytes': 4939415552, 'rss_sampling_seconds': 0.05, 'wall_seconds': 523.7289536349999, 'max_concurrent_clips': 4, 'cpu_seconds': 1542.516578202}\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3226-issue-3303-primary/i3303-triangulation/thread-control.py: OK\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3226-issue-3303-primary/i3303-triangulation/run-thread-control.sh: OK\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3226-issue-3303-primary/i3303-triangulation/replay.py: OK\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3226-issue-3303-primary/i3303-triangulation/fixed-seven-v3/paired.json: OK\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3226-issue-3303-primary/i3303-triangulation/fixed-seven-v3/contended-1.json: OK\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3226-issue-3303-primary/i3303-triangulation/fixed-seven-v3/contended-2.json: OK"
    }
  ]
}
