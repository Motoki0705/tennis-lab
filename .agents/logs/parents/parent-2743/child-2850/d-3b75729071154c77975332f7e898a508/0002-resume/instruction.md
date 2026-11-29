## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T051059Z_aa952a6a4721_i2850-refinement-clip033",
      "name": "i2850-refinement-clip033",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 51.322,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_033 {'verified_input': 3.6564801150088897, 'model': 2.841295652993722, 'comparison': 33.13846816700243}\nCompared 1 clips on CPU in 40.30 s\nelapsed_wall_s=50.88 peak_rss_kib=1341780\ntrue\nhead dd75dc1c9708881360f28f1a83b6b0a56063b6cb elapsed_s 40.298706578993006 peak_rss_kib 1341780\nwindows 30 cases 510 future {'heading': 0.0, 'pose': 0.0, 'root': 0.0} reprojection {'common_points_px': {'median': 3.101193150933124, 'n': 108640, 'p95': 10.681339663480239, 'rms': 5.590076361885371}, 'fixed_points': 109107, 'missing_points': 467, 'scope': 'input_view_reprojection', 'valid_points_px': {'median': 3.101193150933124, 'n': 108640, 'p95': 10.681339663480239, 'rms': 5.590076361885371}}\nndows 30 cases 510 future {'heading': 0.0, 'pose': 0.0, 'root': 0.0} reprojection {'common_points_px': {'median': 3.1645642546794077, 'n': 108640, 'p95': 11.254973810337379, 'rms': 5.795340159176981}, 'fixed_points': 109107, 'missing_points': 467, 'scope': 'input_view_reprojection', 'valid_points_px': {'median': 3.1645642546794077, 'n': 108640, 'p95': 11.254973810337379, 'rms': 5.795340159176981}}\n 510 future {'heading': 0.06673333333333353, 'pose': 0.0, 'root': 0.0} reprojection {'common_points_px': {'median': 3.1021391337805904, 'n': 108640, 'p95': 10.69099462622841, 'rms': 5.590577937329315}, 'fixed_points': 109107, 'missing_points': 467, 'scope': 'input_view_reprojection', 'valid_points_px': {'median': 3.1021391337805904, 'n': 108640, 'p95': 10.69099462622841, 'rms': 5.590577937329315}}\ns 510 future {'heading': 0.0, 'pose': 0.13346666666666618, 'root': 0.0} reprojection {'common_points_px': {'median': 3.101193150933124, 'n': 108640, 'p95': 10.681339663480239, 'rms': 5.590076361885371}, 'fixed_points': 109107, 'missing_points': 0, 'scope': 'input_view_reprojection', 'valid_points_px': {'median': 3.1024197299242324, 'n': 109107, 'p95': 10.739711587073991, 'rms': 5.654986107545388}}\ns 510 future {'heading': 0.0, 'pose': 0.13346666666666618, 'root': 0.0} reprojection {'common_points_px': {'median': 3.101193150933124, 'n': 108640, 'p95': 10.681339663480239, 'rms': 5.590076361885371}, 'fixed_points': 109107, 'missing_points': 0, 'scope': 'input_view_reprojection', 'valid_points_px': {'median': 3.1024197299242324, 'n': 109107, 'p95': 10.739711587073991, 'rms': 5.654986107545388}}"
    }
  ]
}
