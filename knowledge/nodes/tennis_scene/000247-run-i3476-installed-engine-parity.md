---
id: run-i3476-installed-engine-parity
type: run
task: tennis_scene
sequence: 247
recorded_at: '2026-12-13'
title: 既定のCLIP-ReID・HMR2・GVHMRの配置済みエンジンをclip_027で照合
issue: 3476
provider: codex
session: 01a263e9-f697-7f50-bd8e-639c283f4a29
date: '2026-12-13'
status: done
summary_impact: updated
config:
  data: meiji_4cam/video_000/clip_027
  reference: pytorch_fp32
  candidate: tensorrt_fp16
  device: NVIDIA GeForce RTX 5060 Ti
  pytorch: 2.15.0+cu132
  tensorrt: 10.14.1.48.post1
metrics:
  elapsed_seconds: 230.324
  clip_reid_crops: 80
  body_sequences: 4
  frames_per_sequence: 117
  clip_feature_cosine_p05: 0.99998771
  clip_feature_relative_l2_p95: 0.00495789
  hmr2_feature_cosine_p05: 0.99999200
  hmr2_feature_relative_l2_p95: 0.00400536
  hmr2_joints_mm_p95: 4.05424
  hmr2_rotation_deg_p95: 0.19019
  gvhmr_joints_mm_p95: 8.54319
  gvhmr_rotation_deg_p95: 0.11154
repro:
  commit: 28aa4568a41f8b5f3d9f950902a829cfdc41c33a
  branch: codex/parent-3476-issue-3476-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: sha256sum --check /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-remaining-parity/SHA256SUMS
    && timeout --kill-after=20s 600s bash /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-remaining-parity/repro.sh
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-clip027-tensorrt/data/tennis_multiview/matches/match_001/clips/clip_027/scene
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-remaining-parity/metrics.json
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3476-issue-3476-primary/i3476-tensorrt-install/repo/.venv/bin/python
artifacts:
  run_dir: knowledge/runs/run-i3476-installed-engine-parity
  log: .training_queue/logs/0-8202912103280849264_2026-12-12T15-04-56-719150735Z_1299433_i3476-installed-engine-parity.log
parents:
- run-i3476-clip027-default-tensorrt
- run-i3476-tensorrt-install-parity
- run-i2297-clipreid-tensorrt
- run-i2303-vit-tensorrt
- run-i2305-gvhmr-tensorrt
relations: []
papers: []
tags:
- tensorrt
- parity
---

## 考察 / Findings

RTX 5060 Ti（compute capability 12.0）、TensorRT 10.14.1.48.post1 で、既定の `ckpt/tensorrt/` に配置した CLIP-ReID・HMR2・GVHMR の3エンジンを PyTorch 2.15.0+cu132 の FP32 出力と照合した。実行版は `28aa4568a41f8b5f3d9f950902a829cfdc41c33a`。読み込んだ plan の SHA-256 は導入時の台帳と標準再構成の実行記録に一致した。3モデルとも共通基準に適合し、照合の所要時間は230.32秒だった。 [指標・基準・エンジンの SHA-256](../../runs/run-i3476-installed-engine-parity/metrics.json) · [標準再構成の実行記録](000246-run-i3476-clip027-default-tensorrt.md)

- CLIP-ReID は、RTMPose-X の照合で固定した4カメラ×5フレームの同じ80枠を、標準の CLIP-ReID の前処理で crop にした。各方式に同じ batch 16 の crop を渡し、1,280次元の正規化特徴を比較した。
- HMR2 は、標準再構成の選手4人の各117フレームを使った。両方式で同じ crop を batch 16 で処理した。1,024次元の特徴を直接照合し、特徴だけを同じ FP32 の GVHMR に渡してカメラ座標の身体も比較した。
- GVHMR は、標準再構成で使った2D関節・人物枠・カメラ内部パラメータ・保存済みHMR2特徴を両方式に固定した。batch 4 の各117フレームを使った。HMR2・GVHMR とも同じ SMPL-X 再構成で得た7,956のCOCO-17関節と、ルートを含む回転を照合した。 [入力の固定値](../../runs/run-i3476-installed-engine-parity/clip-inputs.json) · [照合スクリプト](../../runs/run-i3476-installed-engine-parity/compare-installed-engines.py)

| モデル | 特徴 cosine P05 ≥ 0.995 | 特徴相対 L2 P95 ≤ 0.05 | 関節差 P95 ≤ 10 mm | 回転差 P95 ≤ 1° |
| --- | ---: | ---: | ---: | ---: |
| CLIP-ReID | 0.99998771 | 0.004958 | — | — |
| HMR2 | 0.99999200 | 0.004005 | 4.054 mm | 0.190° |
| GVHMR | — | — | 8.543 mm | 0.112° |

i2363 と今回の `model.onnx` を末尾までバイト比較した。3モデルとも重みの SHA-256 は一致し、ONNX の差分は `producer_version` の `2.13.0` → `2.15.0` を表すオフセット16（0始まり）の1バイトだった。再生成した plan の SHA-256 は i2363 と異なる。上表は今回の plan の結果である。 [ONNXの比較記録](../../runs/run-i3476-installed-engine-parity/onnx-byte-diff.json)

再現には、上記と同じシーン実装、照合済みの `ckpt/`、既存の標準再構成の `scene` ディレクトリと対応する `media` が必要。リポジトリのルートから、以下のように用意したパスを渡す。共有GPUでは `all` 枠を使う。 [再現入口](../../runs/run-i3476-installed-engine-parity/repro.sh) · [実行した起動スクリプト](../../runs/run-i3476-installed-engine-parity/launch.sh) · [キューの実行コマンド](../../runs/run-i3476-installed-engine-parity/queue-repro.sh)

```bash
bash knowledge/runs/run-i3476-installed-engine-parity/repro.sh "$scene_dir" "$new_metrics_json" "$scene_python"
```

標準GVHMRのプロファイルは、後続の修正で2,048サンプルまで拡張した。E2Eの速度と後段の品質は未確認。 [標準GVHMRの境界と出力の照合](000248-run-i3476-r2-gvhmr-profile.md)
