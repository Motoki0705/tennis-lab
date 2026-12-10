## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T154756Z_81804f94ca06_i3490-review-starts",
      "name": "i3490-review-starts",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 200.717,
      "log": "[local path]",
      "log_excerpt": "primary/match-sequence/input/match-default.json\"], \"head\": \"6e486b5739bd5b7efa56fc2ee98206a9995ca4f9\", \"fixed_sha256\": \"f809d6c4aee913c49b8e99c23fc4d8d21f91c68481d0b83d3964f66e71f89476\", \"fixed_stable_sha256\": \"f7a2b8625f668b04018e9b10ac13218e9b70a2a0a1eb24a52f05ccc788ef995f\", \"rerun_stable_sha256\": \"f7a2b8625f668b04018e9b10ac13218e9b70a2a0a1eb24a52f05ccc788ef995f\", \"differences\": 0, \"points\": 69}\nnresolved\"], \"split\": \"train\", \"holds\": [\"point_start_unresolved\"], \"wrong\": [], \"predicted_points\": 0}, \"video_000/clip_048\": {\"reference_start_frame\": 124, \"observed_serve_anchors\": [[535, \"e012\"]], \"projected_start_frames\": [null], \"local_holds\": [\"point_start_unresolved\"], \"split\": \"test\", \"holds\": [\"point_start_unresolved\"], \"wrong\": [], \"predicted_points\": 0}}, \"newly_held_since_review\": {}}"
    },
    {
      "job_id": "20261204T154756Z_24e4eef67138_i3490-review-parity-before",
      "name": "i3490-review-parity-before",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 597.419,
      "log": "[local path]",
      "log_excerpt": " Container tennis-i3490-review-before-postgres-1 Creating \n Container tennis-i3490-review-before-postgres-1 Created \n Container tennis-i3490-review-before-postgres-1 Starting \n Container tennis-i3490-review-before-postgres-1 Started \n Container tennis-i3490-review-before-postgres-1 Waiting \n Container tennis-i3490-review-before-postgres-1 Healthy \nSelected pinned conditions: ['B-control-0-s42', 'B5-0.001-s42', 'E-control-0-s42', 'E4-1-s42', 'E4-5-s43']\nle\": 343572, \"Threads\": 1, \"VmHWM\": 1481180, \"VmRSS\": 1235560, \"allocated_blocks\": 2874550, \"condition\": \"B-control-0-s42\", \"fd\": 835, \"gc_collections\": [11147, 1013, 21], \"gc_counts\": [3, 4, 27], \"malloc_free_kib\": 126152, \"malloc_in_use_kib\": 254431, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002886\", \"seconds\": 294.363, \"sql_compiled_cache\": 66, \"stage\": \"case_complete\"}\nssFile\": 340500, \"Threads\": 1, \"VmHWM\": 1565844, \"VmRSS\": 1432828, \"allocated_blocks\": 2888553, \"condition\": \"B5-0.001-s42\", \"fd\": 835, \"gc_collections\": [20309, 1846, 31], \"gc_counts\": [3, 3, 97], \"malloc_free_kib\": 81870, \"malloc_in_use_kib\": 255133, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002886\", \"seconds\": 366.194, \"sql_compiled_cache\": 66, \"stage\": \"case_complete\"}\nile\": 367312, \"Threads\": 1, \"VmHWM\": 1565844, \"VmRSS\": 1299568, \"allocated_blocks\": 2887897, \"condition\": \"E-control-0-s42\", \"fd\": 835, \"gc_collections\": [27876, 2534, 37], \"gc_counts\": [3, 2, 41], \"malloc_free_kib\": 82418, \"malloc_in_use_kib\": 254585, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002886\", \"seconds\": 426.304, \"sql_compiled_cache\": 66, \"stage\": \"case_complete\"}\n \"RssFile\": 366376, \"Threads\": 1, \"VmHWM\": 1565844, \"VmRSS\": 1309184, \"allocated_blocks\": 2887774, \"condition\": \"E4-1-s42\", \"fd\": 835, \"gc_collections\": [34482, 3134, 47], \"gc_counts\": [3, 8, 35], \"malloc_free_kib\": 118533, \"malloc_in_use_kib\": 254646, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002886\", \"seconds\": 478.865, \"sql_compiled_cache\": 67, \"stage\": \"case_complete\"}\n \"RssFile\": 365288, \"Threads\": 1, \"VmHWM\": 3637256, \"VmRSS\": 1285276, \"allocated_blocks\": 2881622, \"condition\": \"E4-5-s43\", \"fd\": 835, \"gc_collections\": [45452, 4131, 59], \"gc_counts\": [3, 11, 53], \"malloc_free_kib\": 81904, \"malloc_in_use_kib\": 255099, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002886\", \"seconds\": 580.277, \"sql_compiled_cache\": 67, \"stage\": \"case_complete\"}"
    },
    {
      "job_id": "20261204T154756Z_43ef1b932502_i3490-review-parity-after",
      "name": "i3490-review-parity-after",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 599.075,
      "log": "[local path]",
      "log_excerpt": " Container tennis-i3490-review-after-postgres-1 Creating \n Container tennis-i3490-review-after-postgres-1 Created \n Container tennis-i3490-review-after-postgres-1 Starting \n Container tennis-i3490-review-after-postgres-1 Started \n Container tennis-i3490-review-after-postgres-1 Waiting \n Container tennis-i3490-review-after-postgres-1 Healthy \nSelected pinned conditions: ['B-control-0-s42', 'B5-0.001-s42', 'E-control-0-s42', 'E4-1-s42', 'E4-5-s43']\nile\": 343576, \"Threads\": 1, \"VmHWM\": 1480756, \"VmRSS\": 1361544, \"allocated_blocks\": 2886906, \"condition\": \"B-control-0-s42\", \"fd\": 835, \"gc_collections\": [11107, 1009, 20], \"gc_counts\": [3, 8, 89], \"malloc_free_kib\": 60245, \"malloc_in_use_kib\": 254170, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002874\", \"seconds\": 295.352, \"sql_compiled_cache\": 66, \"stage\": \"case_complete\"}\nsFile\": 340528, \"Threads\": 1, \"VmHWM\": 1533564, \"VmRSS\": 1261080, \"allocated_blocks\": 2882642, \"condition\": \"B5-0.001-s42\", \"fd\": 835, \"gc_collections\": [20273, 1842, 27], \"gc_counts\": [3, 11, 43], \"malloc_free_kib\": 59572, \"malloc_in_use_kib\": 254843, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002874\", \"seconds\": 367.047, \"sql_compiled_cache\": 66, \"stage\": \"case_complete\"}\ne\": 367304, \"Threads\": 1, \"VmHWM\": 1533564, \"VmRSS\": 1397536, \"allocated_blocks\": 2895730, \"condition\": \"E-control-0-s42\", \"fd\": 835, \"gc_collections\": [27841, 2530, 36], \"gc_counts\": [3, 11, 149], \"malloc_free_kib\": 60092, \"malloc_in_use_kib\": 254323, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002874\", \"seconds\": 429.126, \"sql_compiled_cache\": 66, \"stage\": \"case_complete\"}\n2, \"RssFile\": 366356, \"Threads\": 1, \"VmHWM\": 1533564, \"VmRSS\": 1280148, \"allocated_blocks\": 2889246, \"condition\": \"E4-1-s42\", \"fd\": 835, \"gc_collections\": [34438, 3130, 45], \"gc_counts\": [3, 8, 35], \"malloc_free_kib\": 60046, \"malloc_in_use_kib\": 254370, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002874\", \"seconds\": 481.09, \"sql_compiled_cache\": 67, \"stage\": \"case_complete\"}\n \"RssFile\": 365296, \"Threads\": 1, \"VmHWM\": 2082980, \"VmRSS\": 1311956, \"allocated_blocks\": 2883408, \"condition\": \"E4-5-s43\", \"fd\": 835, \"gc_collections\": [45411, 4128, 57], \"gc_counts\": [3, 3, 49], \"malloc_free_kib\": 100636, \"malloc_in_use_kib\": 254619, \"malloc_mmap_kib\": 7904, \"method\": null, \"npy_maps\": 828, \"pid\": \"1002874\", \"seconds\": 582.821, \"sql_compiled_cache\": 67, \"stage\": \"case_complete\"}"
    },
    {
      "job_id": "20261204T154756Z_bd99aee08ad6_i3490-review-rss",
      "name": "i3490-review-rss",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1121.445,
      "log": "[local path]",
      "log_excerpt": "        \"RssAnon\": 908568,\n        \"RssFile\": 364720,\n        \"VmRSS\": 1273288\n      },\n      \"case\": \"E4-5-s43-repeat-10\",\n      \"difference_percent\": 4.9625941419594435,\n      \"fd\": 835,\n      \"npy_maps\": 828,\n      \"trimmed\": true\n    }\n  ]\n}"
    },
    {
      "job_id": "20261204T154756Z_51615db75b3d_i3490-review-prepush",
      "name": "i3490-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 269.949,
      "log": "[local path]",
      "log_excerpt": "run knowledge-reproduction ('knowledge/runs/run-i3449-sequence-error-propagation/replay_conditions.py' matches 'knowledge/runs/**')"
    }
  ]
}
