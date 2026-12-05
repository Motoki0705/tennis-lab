# Person feature split reference

`person-features-before-split.npz` was generated with the pre-split
`FeatureExtractor` and `PersonTrackingModule` at commit `f7b016700`.
It contains 64 frames, 122 original detection rows and deterministic CPU model
outputs. Rows are sparse, poses reverse the ordering of two geometrically
identical people after frame 10, frames 15/16 and the trailing frame are empty.
The fake pose preserves raw confidence 1.4; the unprompted CLIP fake returns a
unit vector in the adopted 1280-dimensional space. AFLink returns identity
links. Real StrongSORT, GSI and court selection run without substitution.

`person-tracking-before-split.npz` and `person-selection-before-split.json`
freeze every tracking evidence array, GSI coordinates/masks, selection/group
axes and selection diagnostics produced by those original components.
The reference has IDs 1/2, four interpolated positions and 118 selected real
observations. Tests compare exact values after reloading the new feature
artifacts. Real model/GPU acceptance is separate from this CPU contract.

# Recipe graph reference

`recipe_graphs_before_split.json` records the plans built at
`4c1601a5a44217453d9bf8f96b3d48323a81a83a` using the CPU inputs in
`test_recipe_graphs.py`. The cases cover the standard, FastHMR and ECPose
recipes, the single- and multi-view monocular PLCS overrides, and multiview
prepare and run. Each node row records its component and assembler, output
schema version, execution mode, settings digest, scheduling and load guards,
and each input port and producer. The snapshot also includes the scene node
and the publication model identity digest per stage. The digests substitute
the temporary root and the synthetic Court checkpoint's Torch serialization hash.

# 旧追跡・選別スキーマの拒否

`main_fp32_cache.tar.gz` は、main `dcd6534594f73cca12a45c2d9afaa8ac09d48bc7` の
`TennisSceneOrchestrator` と `ClipStore` が保存した3camera・24frameのfixtureです。
`test_pipeline_cache.py` はこのアーカイブの追跡v5と選別v2を使い、
現行の追跡v7と選別v3の実行計画が `execute` では再生成を選び、`load` では停止することを検証します。
