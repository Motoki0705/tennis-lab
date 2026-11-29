---
id: run-i2743-player-motion-d0
type: run
task: tennis_scene
sequence: 111
recorded_at: '2026-11-29'
title: 明治4カメラの人物heading・欠落と表示経路の診断
issue: [2743, 2852]
provider: codex
date: '2026-11-29'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v5
  evaluation_split: val
  evaluation_manifest_sha256: 6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609
metrics:
  clips: 11
  player_frames: 36380
  raw_mesh_valid_player_frames: 35677
  renderer_mesh_submissions: 35677
  raw_mesh_gap_episodes: 47
  placement_rejected_player_frames: 86
  d0_eligible_gap_episodes: 24
  strong_signed_reference_player_frames: 28540
  wrap_episodes: 252
  unresolved_heading_episodes: 12
  blender_default_filled_gap_episodes: 29
  blender_default_filled_player_frames: 105
  blender_default_fills_outside_d0_eligible_episodes: 5
artifacts:
  run_dir: knowledge/runs/run-i2743-player-motion-d0
  output_dir: outputs/i2743-d0-display
repro:
  command: bash knowledge/runs/run-i2743-player-motion-d0/repro_display.sh outputs/i2743-d0-readback outputs/i2743-d0-display-repro
parents:
- run-meiji-multiview-scene
relations: []
papers: []
tags:
- meiji_4cam
- player_motion
- scene_result
---

## 考察 / Findings

固定した明治v5のvalidationで、短い内部欠落の補完候補24件・86 player-frameはすべて身体配置で棄却されていた。内81 frameは有効なrootとheadingを持つため、姿勢・メッシュ欠落の扱いを優先する。前後を区別する観測幾何を得られるframeは87.95%。保存後の急変12件は強い観測支持が両端に揃わず、下流の誤反転処理を選定する根拠は不足する。 [固定入力・原因別診断](../../runs/run-i2743-player-motion-d0/README.md)

表示段では保存meshが有効な35,677 player-frameすべてをraw rendererが描画に渡した。Blender exportの既定の頂点補間は105 frameを追加し、うち19 frameは身体区間や対応の条件でD0が除外した。clip 024 P1のf229では端点の身体回転差151.36°に対し、補間後の辺長中央値が端点基準の59.5%まで縮んだ。 [表示追診と実PC2の読み戻し](../../runs/run-i2743-player-motion-d0/display.md)

標準pipelineの採用構成・判断は維持する。固定された観測とrendererの確認結果は、後段の可視化におけるmaskと、身体姿勢から補完する条件の比較に利用する。
