[PR #4328](https://github.com/Motoki0705/tennis-lab/pull/4328) の作業ブランチに、5モデルの TensorRT FP16 既定化を実装しました。エンジンは `ckpt/` 配下で解決し、導入時にローカルGPUで生成・検査します。明示の `people_runtime=pytorch` も追加しました。ローカルコミットは `d2288989d2cc404d028ae28a04c7f2cdab6f356a` です。

関連テスト10件と pre-commit が通りました。広めのテストで見つかった可視化テストの `input` 未指定エラーは、ベースラインとの照合が残っています。

共有GPUで独立 clone からの `scene` 導入を開始しました。再開後に、5エンジンの生成・照合結果を確認し、RF-DETR-L・RTMPose-X の PyTorch 出力照合と、人物モデルの上書きなしでの `clip_027` 再構成へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8202928339737121865_2026-12-12T10-34-20-262878134Z_3130284_i3476-tensorrt-clean-install.job"]},"pr":4328,"head":"3e7e5843aa4c6987bd2ac78e9419887875d6c077","verification":[{"status":"passed","summary":"ローカル版d2288989dでエンジン設定・失敗時の停止・match入口・独立導入の関連テスト10件に合格し、pre-commitを通過"},{"status":"failed","summary":"広めの検証で可視化テスト1件がinput未指定で失敗。変更前との照合は未実施"},{"status":"not_run","summary":"TensorRTの実GPU検証は導入jobの結果待ち。clip_027の再構成は導入結果の確認後に実行"}]}