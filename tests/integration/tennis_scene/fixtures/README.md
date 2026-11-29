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

`recipe_graphs_before_split.json` starts from the plans built at
`4c1601a5a44217453d9bf8f96b3d48323a81a83a` using the CPU inputs in
`test_recipe_graphs.py`. The cases cover the standard, FastHMR and ECPose
recipes, the single- and multi-view monocular PLCS overrides, and multiview
prepare and run. Each node row records its component and assembler, output
schema version, execution mode, settings digest, scheduling and load guards,
and each input port and producer. The snapshot also includes the scene node
and the publication model identity digest per stage. The digests substitute
the temporary root and the synthetic Court checkpoint's Torch serialization hash.

The placement comparison regenerated the affected settings digests from the
same nine `_snapshot` cases. Standard `player_triangulation` records only its
own settings, including the assembler's visibility threshold. `body_placement`
in the standard family and multiview run records the orientation and window
solver settings. The ball points v5 snapshot includes the assembler, settings
digest, output schema, and consumer input ports. To regenerate, collect each
test's `_snapshot` output before `_assert_baseline` and compare every row against
the previous expectations before replacing the fixture.

# FP32キャッシュ互換テスト

`main_fp32_cache.tar.gz` は、共有court sideを取り込んだmain `dcd6534594f73cca12a45c2d9afaa8ac09d48bc7` の
`TennisSceneOrchestrator` と `ClipStore` が保存した3camera・24frameのfixture。
既存の `test_auto_pipeline.py` の数値と仮の重みを使い、モデル推論を固定の出力に置き換えている。
他のディレクトリで開けるよう、入力動画・重みのidentityに相対パスを使う。
`baseline.json` は同じ実行の公開identityとソースファイルのSHA-256を保持する。

このfixtureはC3以前の追跡v5・選別v2を保持する。C3ではencoderの完全identityを追跡証拠へ保存するため、
追跡v6・選別v3への再生成を要求する。過去fixtureは変更せず、この拒否条件を検証する。
既定FP32と明示FP32の再利用には、固定main `603823383cd941941556cafdcbc98ff67a19f51f` の
コミット済みソースから計算したcode digestを使う。現行schemaの小型storeとdatasetの公開マーカーをそのdigestで保存し、
現行のorchestratorで既存componentをexecute/loadから再利用し、公開済みannotationを `overwrite=false` で受理できることを調べる。
`phase2_main_source_digests.json.gz` の `sources` は `git archive` で取り出した固定mainの全 `src/**/*.py` のSHA-256。
`revised_paths` は固定mainからバッチ化・記録のPRで変わったPythonファイルの一覧。
`patch_sources` は `patch_commit` のGitに保存された各ファイルのSHA-256。テストはこの2時点の
固定ハッシュを合成して当時のバッチ化パッチを再現する。パッチ内の設定台帳などに追加の編集があれば、
その編集を反映した識別子を採用することも検査する。

過去fixtureを再生成する場合は、元のfixtureと同じ版の生成スクリプトを使う。

```bash
worktree=$(pwd)
baseline=$(mktemp -d)
scratch=$(mktemp -d)
git archive dcd6534594f73cca12a45c2d9afaa8ac09d48bc7 src tests/unit/tennis_scene/pipeline/test_auto_pipeline.py |
    tar -x -C "$baseline"
git show \
    3f47e1bc7176318477f58279aade1db1d1deba39:tests/integration/tennis_scene/test_fp32_cache_compatibility.py \
    > "$scratch/generate_fp32_fixture.py"
cd "$baseline"
PYTHONPATH="$baseline" "$worktree/.venv/bin/python" \
    "$scratch/generate_fp32_fixture.py" \
    "$scratch" "$worktree/tests/integration/tennis_scene/fixtures/main_fp32_cache.tar.gz"
```
