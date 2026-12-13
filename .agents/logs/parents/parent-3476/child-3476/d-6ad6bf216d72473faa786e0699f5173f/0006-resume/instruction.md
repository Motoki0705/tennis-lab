# #3476 委任の追加文脈（2026-12-12）: TensorRT FP16 の既定化を PR #4328 に加える

## 今回の範囲

2026-12-12 に人間が判断し、合意を改めた（`parent-session:agreed:revision:2`）。
- 人物モデル5つ（RF-DETR-L・RTMPose-X・HMR2・CLIP-ReID・GVHMR）の `pipeline.yaml` の既定を TensorRT FP16 にする。
- エンジンは `ckpt/` の固定の場所に置き、ファイルは配布しない。
- 導入のときに、利用者の GPU でエンジンを作る。

これを、同じ PR #4328 に加える。満たすのは、合意記録の受入条件「今回の切替」の全項目である。今の PR は、検出・姿勢を PyTorch FP16（autocast）で動かしている。clip_027 の確認も、その方式で行ったものである。この部分は、合意の新しい方針に合わせて改める。

「切替の後の残作業」は今回の PR に含めない。先読み・非同期転送（#3301）と固定7本の比較がこれに当たる。Issue 本文の改訂は、親が済ませた。

## 親が調べて分かっていること（確認は各自で）

- **エンジンの場所の解釈:** `src/submodules/configuration.py:78` は、エンジンの場所を `PathRole.ARTIFACT`（outputs 基準で、worktree ごとに変わる）で解決している。合意では `ckpt/` から数えた固定の場所にする。
  - 各 worktree の `ckpt/` は、メインcheckout の `ckpt/` へのリンクである（`.agents/ops/storage_tier/README.md` の表）。
  - 解決の役割を変えると、過去の実行記録の上書きはそのままでは使えなくなる。過去の実行記録とは、i2363・i3304 の `paths.artifact_root=…` と `engines=[tensorrt/…]` のことである。影響を PR 本文に書く。
- **環境の照合:** 環境は完全一致で照合される（`src/utils/models/tensorrt_artifacts.py:231`）。照合するのは GPU 名・compute capability・TensorRT の版である。
  - 今の不一致のエラーは、作り直しの方法を示していない。合意では、作り直しの方法を示して停止する。
- **照合済みの既存エンジン:** HMR2・CLIP-ReID・GVHMR のエンジンは i2363 で照合済みで、置き場所はメインcheckout の `.worktree-outputs/parent-2278-issue-2363-primary/tensorrt/` 配下にある。
  - 3つのエンジンの場所:
    - `hmr2/256x256/i2363-qualification-v1`
    - `clip/256x128/i2363-qualification-v1`
    - `gvhmr/l2-177-1055/i2363-qualification-v1`
  - これらの環境は「NVIDIA GeForce RTX 5060 Ti / (12, 0) / TensorRT 10.14.1.48.post1」で、5つ合わせて約 6.5 GB ある（DINO・ViTPose を含む）。
  - 本番で使った batch の大きさは、hmr2 が 16、clip_reid が 16、gvhmr が 4。全体の上書きは `knowledge/runs/run-i3304-fixed-seven-e2e/execution.json` にある。
  - 使い回すか作り直すかは任せる。使い回す場合は SHA-256 を保ち、元の照合記録への参照を残す。
- **新しいエンジン:** RF-DETR-L・RTMPose-X のエンジンは、`src/tennis_scene/scripts/tensorrt.py` で作れる。
  - 比較のときの条件と結果は、次の2つにある。
    - `knowledge/nodes/player_detection/000010-run-meiji-rfdetr-large-speed.md`
    - `knowledge/nodes/tennis_scene/000091-run-meiji-topdown-pose-comparison.md`
  - batch の大きさは、Issue の未決事項3の推奨に従う（RF-DETR-L は 1、RTMPose-X は 8）。
- **導入でのインストール:** `.spin/bootstrap.sh` の `scene` は `--extra rfdetr` を入れるが、`tensorrt` の extra（`pyproject.toml` の optional-dependencies）は入れない。
  - 導入の手順を確かめるには、`scripts/prepare_clean_install.py` を使える。これは独立した clone で導入をなぞり、推論の手前で止まる。
- **TensorRT を使うかの判定:** `SubmoduleRuntimeConfig.uses_tensorrt`（`src/submodules/configuration.py:444`）は、rfdetr_l・rtmpose_x のエンジンを見ていない。既定が TensorRT になると、この判定に頼る分岐が誤る。
- **PyTorch の明示の指定:** HMR2・CLIP-ReID・GVHMR は、PyTorch では fp32 だけを受け付ける（`_backend_config`）。
  - CPU や、エンジンのない GPU で PyTorch を使う明示の指定は、テストや TensorRT のない環境で必要になる。
  - 1つの指定で5モデルをまとめて切り替えられると扱いやすい。形は任せる。
- **他の GPU の環境:** Colab（L4）と meiji-ia（A100）は GPU が違う。
  - そこでエンジンを作るか、PyTorch の明示の指定を使う。このことを文書に書く。
  - `ckpt/` を他の環境へ同期すると、このGPU用のエンジンも同期される。その場合も、照合で止まることを確かめる。
- **新しい ckpt の単位:** `ckpt/` の新しい最上位ディレクトリ（例 `ckpt/tensorrt`）は、新しい checkpoint の単位になる。
  - E: への mirror は日次で行われ、それまでは CUDA CI から見えない（`.agents/ops/storage_tier/README.md` の Checkpoint units）。
  - mirror や index を自分で実行しない。必要になったら報告する。
- **後段の閾値:** confidence の閾値は変えない。

## 動作の確認

- **1本の再構成:** 人物モデルの上書きをしない既定で、`meiji_4cam/video_000/clip_027` の標準の再構成を最後まで完了させる。
  - コートは前回と同じ shared court を使う。
  - 5モデルが TensorRT FP16 で動いたことを、実行記録で示す。
  - wall も記録する。前回の PyTorch FP16 の 445.96 秒は参考値で、速度の判定はしない。
- **導入のエンジン作成:** 導入のエンジン作成の手順を、このGPUで実際に実行して確かめる。
- **GPU の使い方:** GPU を使う実行（エンジンの作成・照合を含む）は、メインcheckout の共有 training queue（`.training_queue/`）に `--resource all` で投入する。
  - queue のワーカーは、親が起動済みである。
- **PR 本文:** 日本語で、合意の改定と検証の結果を反映する。
