# #3476 委任の追加文脈（2026-12-11）

## 今回の範囲

Issue本文の「全体方針」には「品質を確かめる前に既定を変えない」とあるが、2026-12-11 に人間が「今すぐ既定だけ切替」を選んだ。今回のPRは、合意記録（execution_basis）の受入条件「今回の切替」だけを満たす。
次の残作業は今回のPRに含めない: TensorRT FP16 エンジンの作成、先読み・非同期転送（#3301）の新モデル対応、固定7本のE2E比較。Issue本文の改訂は親が行う。

## 親が調べて分かっていること（確認は各自で）

- 重みは未配置。`ckpt/rfdetr/`・`ckpt/rtmpose/` が無い。submodules README の `install_people_model_checkpoint` で配置し、SHA-256 を照合する。`ckpt/` は全worktreeでメインcheckoutを共有する。新しい ckpt の単位は、日次の周期で E: に mirror されるまで CUDA CI からは見えない（`.agents/ops/storage_tier/README.md` の Checkpoint units）。CIで必要になったら、mirror を自分で実行せずに報告する。
- 本番の match_pipeline は DINO・ViTPose の精度だけを FP16 に上書きしている（`src/tennis_scene/match_pipeline/__main__.py:162-163`）。既定を変えるとこの上書きは効かなくなる。合意では、新しいモデルの FP16（PyTorch の CUDA autocast。`RFDetrPersonDetector`・`RTMPoseXPose2D` は対応済み）に置き換える。同じ記述が `src/tennis_scene/README.md:212-213` にある。
- 精度を直接読む箇所が他にもある（例: `src/tennis_scene/pipeline/direct_annotation/__init__.py:84` は `runtime.dino_detector`・`runtime.vitpose` の precision を選択に関係なく読む）。既定を参照する入口と、こうした旧モデル前提の箇所を一覧にして、PR本文に載せる。
- `src/submodules/configuration.py:446` の `SubmoduleRuntimeConfig.uses_tensorrt` は rfdetr_l・rtmpose_x の engines を見ていない（`PeopleModelConfig.uses_tensorrt` は見ている）。TensorRT は今回の対象外だが、既定の切替で誤った分岐になるなら直す。
- 後段の confidence の閾値は変えない。

## 動作の確認

- 新しい既定で、固定7本のうち1本（例: `meiji_4cam/video_000/clip_027`）の標準の再構成を最後まで完了させる。品質の判定はしない。完了したことと、wall・成果物の場所を記録する。
- GPU を使う実行は、メインcheckoutの共有 training queue（`.training_queue/`）に `--resource all` で投入する。queue のワーカーは親が起動済み。
