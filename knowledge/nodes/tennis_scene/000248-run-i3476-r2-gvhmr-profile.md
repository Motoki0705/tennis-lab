---
id: run-i3476-r2-gvhmr-profile
type: run
task: tennis_scene
sequence: 248
recorded_at: '2026-12-13'
title: 標準GVHMRのTensorRTプロファイルを2,048サンプルまで照合
issue: 3476
provider: codex
session: 01a263e9-f697-7f50-bd8e-639c283f4a29
date: '2026-12-13'
status: done
summary_impact: updated
config:
  data: meiji_4cam/video_000/clip_027
  engine: tensorrt/gvhmr/l2-177-2048/b1-4
  reference: pytorch_fp32
  candidate: tensorrt_fp16
  device: NVIDIA GeForce RTX 5060 Ti
  tensorrt: 10.14.1.48.post1
metrics:
  profile_cases: 2
  maximum_sampled_frames: 2048
  compared_joints: 7956
  joints_mm_p95: 8.641105
  rotation_deg_p95: 0.117358
  verification_elapsed_seconds: 89.045
repro:
  commit: 0cf2e2397e0b0576e587f6ddeab9256882abed69
  branch: codex/parent-3476-issue-3476-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: test "$(git rev-parse HEAD)" = 0cf2e2397e0b0576e587f6ddeab9256882abed69
    && sha256sum --check /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-r2-gvhmr-profile/SHA256SUMS
    && timeout --kill-after=20s 1200s bash /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-r2-gvhmr-profile/repro.sh
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-clip027-tensorrt/data/tennis_multiview/matches/match_001/clips/clip_027/scene
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-r2-gvhmr-profile/metrics.json
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-install/repo/.venv/bin/python
artifacts:
  run_dir: knowledge/runs/run-i3476-r2-gvhmr-profile
  log: .training_queue/logs/0-8202906857258989820_2026-12-12T16-32-22-741010179Z_2097695_i3476-r2-gvhmr-profile.log
parents:
- run-i3476-clip027-default-tensorrt
- run-i3476-installed-engine-parity
relations: []
papers: []
tags:
- tensorrt
- parity
---

## 考察 / Findings

標準のフレームサンプリング上限2,048に合わせ、`tensorrt prepare` で GVHMR のエンジンを `ckpt/tensorrt/gvhmr/l2-177-2048/b1-4` に生成した。RF-DETR-L・RTMPose-X・HMR2・CLIP-ReID の既存バンドルは同じコマンドで検査した。実装版は `0cf2e2397e0b0576e587f6ddeab9256882abed69`、環境はRTX 5060 Ti（compute capability 12.0）、TensorRT 10.14.1.48.post1、PyTorch 2.15.0+cu132。生成済みの plan・ONNX・export manifest の SHA-256 は結果JSONの値と一致した。重みとONNXの SHA-256 は、先の1,055サンプル版と同じだった。 [ハッシュと生成プロファイル](../../runs/run-i3476-r2-gvhmr-profile/metrics.json) · [1,055サンプル版の照合](000247-run-i3476-installed-engine-parity.md)

30 fpsの1,200・2,048フレームが標準サンプリングで全フレーム残ることを確認し、同じ系列長の合成入力を batch 4 で新しい plan に与えた。両方で出力の形・有限性、全系列の `length_out`、全フレームの `mask_out` が合格した。 [境界の検査と再現コード](../../runs/run-i3476-r2-gvhmr-profile/verify-profile.py)

`clip_027` は、先行の標準再構成で保存した同じ2D関節・人物枠・カメラ内部パラメータ・HMR2特徴を使った。新しい plan と PyTorch FP32 に4系列×117サンプルを与え、7,956のCOCO-17関節を比較した。関節差P95は8.641 mm（基準10 mm以下）、回転差P95は0.117°（基準1°以下）で合格した。チェックと照合は89.04秒だった。標準再構成の完走は先行版で確認した。E2Eの速度と後段の品質は未確認。 [固定入力](../../runs/run-i3476-installed-engine-parity/clip-inputs.json) · [先行の標準再構成](000246-run-i3476-clip027-default-tensorrt.md)

実装版のリポジトリのルートから、保存済みの `clip_027` の `scene` ディレクトリ、新しい結果JSONのパス、`scene` を導入したPythonのパスを渡す。共有GPUでは `all` 枠を使う。 [再現入口](../../runs/run-i3476-r2-gvhmr-profile/repro.sh) · [キューの実行コマンド](../../runs/run-i3476-r2-gvhmr-profile/queue-repro.sh)

```bash
bash knowledge/runs/run-i3476-r2-gvhmr-profile/repro.sh "$scene_dir" "$new_metrics_json" "$scene_python"
```
