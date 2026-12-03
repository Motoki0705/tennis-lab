---
id: run-i3277-gvhmr-local-refit-g90f45
type: run
task: tennis_scene
sequence: 190
recorded_at: '2026-12-03'
title: 外れ視点の除外とGVHMR境界保持・局所再配置の組み合わせ
issue: [3277, 3308, 3403]
provider: codex
date: '2026-12-03'
status: done
summary_impact: updated
config:
  experiment_id: E014-G90F45
  hypothesis: H013
  validation_reproduction: E015
  benchmark: multiview-v6
  benchmark_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  evaluation_manifest: run-i2743-player-motion-d0
  evaluation_sha256: 6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609
  splits: [val, test]
  decision_rule: meiji_player_gap_heading_v1
  bootstrap_seed: 2855
  bootstrap_replicates: 10000
  placement_overrides:
    exclude_single_outlier_view: true
    outlier_view_heading_window_frames: 8
    outlier_view_heading_max_deg: 45
    gvhmr_boundary_hold: fixed_endpoint
    gvhmr_flip_refit_seed_deg: 90
    gvhmr_flip_refit_grow_deg: 90
    gvhmr_flip_refit_max_deg: 45
    gvhmr_flip_refit_sigma_deg: 10
metrics:
  val_clips: 11
  val_eligible: true
  val_mesh_coverage_pct: 99.91204
  val_mesh_gain_pp: 0.24739
  val_mesh_gain_ci95_pp: [0.11549, 0.43778]
  val_missing_episodes: 13
  val_missing_episodes_delta_ci95: [-53, -14]
  val_severe_135_frames: 22
  val_heading_p95_deg: 17.00394
  val_changed_rows_vs_e008: 65
  test_clips: 11
  test_eligible: true
  test_mesh_coverage_pct: 99.09695
  test_mesh_gain_pp: 0.42165
  test_mesh_gain_ci95_pp: [0.18366, 0.68577]
  test_missing_episodes: 24
  test_missing_episodes_delta_ci95: [-48, -19]
  test_severe_135_frames: 6
  test_heading_p95_deg: 18.00035
  test_recovered_mesh_frames: 127
  test_newly_missing_mesh_frames: 0
repro:
  commit: dded860a3caec44aceab5609a3c1347e408f3de3
  evaluation_commit: 9bdf7f649946b5942475cb6eb52db7cb39ac7c28
  start_commit: 849cdea7e6d973dab28ce6278d59cf8aaeead43b
  validation_preregistration_commit: eea058e4c02f251420ebde902271bf4dfdfbded8
  test_preregistration_commit: 98187680048e4ab98b3ede6ba7e6b50c6e5f81ca
artifacts:
  run_dir: knowledge/runs/run-i3277-gvhmr-local-refit-g90f45
  output_dir: .worktree-outputs/parent-3277-issue-3308-e014/e014/validation.replay.NzmafE
  validation_reproduction_dir: .worktree-outputs/parent-3277-issue-3308-e015/e015/validation.D08gk3
  test_output_dir: .worktree-outputs/parent-3277-final-test-evaluation/final-test
parents:
- run-i2743-player-motion-d0
relations:
- to: run-meiji-player-motion-ablation
  rel: related
  note: v5 で見送った後段の SMPL 補完に続き、公開 v6 の観測を固定して身体配置の上流処理を比較した。
- to: run-i3277-single-view-exclusion-refit
  rel: related
  note: 単一行の再推定で回収行の向きが不安定になったため、E005 の向きの一貫性を条件にした外れ視点の除外を組み合わせた。
- to: run-i3277-gvhmr-boundary-joint-fit
  rel: related
  note: 境界保持で既存の fit が動いた失敗を受け、E007 の既存 fit を固定する配置を組み合わせた。
- to: run-i3277-reference-signed-heading-flip
  rel: related
  note: 参照の符号が誤る区間を映像で確認し、保存 GVHMR を手がかりとする局所再配置に進んだ。
- to: run-i3277-gvhmr-yaw-penalty
  rel: compares
  note: 同じ v6 validation の固定採点で、区間全体の罰則の不適格と、局所再配置の適格を確認した。
papers: []
tags:
- meiji_4cam
- body_placement
- heading
---

## 採用と評価条件

研究 #3277 は、明治 multiview-v6 の最終test 11 clip で `eligible=true` だった E014 の G90F45 を採用した。標準 pipeline へは #3403 の PR #3404 で取り込んだ（merge commit `8c7697a6f3676145aa21de2f652750f376d2ce2d`）。v6 公開物から T2 追跡、代表視点、GVHMR の出力を固定し、身体配置と SceneResult 組立を CPU で再生した。基準は公開 SceneResult と有効 mask・棄却理由・位置・向きの同等性を照合した設定 override なしの replay。評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`、候補commit `dded860a3caec44aceab5609a3c1347e408f3de3`。 [合意した評価条件](https://github.com/Motoki0705/tennis-lab/issues/3277) · [D0 評価manifest](../../runs/run-i2743-player-motion-d0/evaluation-manifest.json) · [取り込み #3403](https://github.com/Motoki0705/tennis-lab/issues/3403)

採否規則 `meiji_player_gap_heading_v1` は短時間消失と強い幾何参照での向きを同格の主指標に置く。clip 単位のペア付き bootstrap（1万回、seed 2855）の95%区間で、一方の改善と他方・副指標の非劣性を求める。heading は両出力に共通する有効行で採点するため、回収した行の品質は別途確認した。 [評価と品質確認](../../research/meiji-player-gap-heading/state.md)

G90F45 は E008 の4設定を引き継ぐ。E005 は単独の外れ視点をゲートから除き、前後8 frame以内の通常ゲートを通った保存行から求めた向きとの差が45°以下なら回収する。E007 は既存 fit を固定し、GVHMR 保存範囲の1 frame外を配置する。E014 で加えた4設定は、補正 yaw の大きさ90°を種と拡張の閾値、罰則の閾値45°・σ 10°とする。E008 の結果を固定して候補区間だけを配置し直し、全行が従来のゲートを通れば置き換える。保存 GVHMR の向きが区間と前後8 frameで計90°以上回る区間は除外した。 [外れ視点の除外 E002](../../research/meiji-player-gap-heading/experiments/E002.md) · [E005](../../research/meiji-player-gap-heading/experiments/E005.md) · [E007](../../research/meiji-player-gap-heading/experiments/E007.md) · [E008](../../research/meiji-player-gap-heading/experiments/E008.md) · [E014](../../research/meiji-player-gap-heading/experiments/E014.md)

## 観測

| split | 指標 | 基準 | G90F45 | 候補−基準［95%区間］ |
|---|---|---:|---:|---:|
| validation（11 clip） | mesh 可用率 | 99.66465% | 99.91204% | +0.24739 pp [+0.11549, +0.43778] |
| validation | 消失区間 | 46 | 13 | −33 [−53, −14] |
| validation | 強い参照との差が135°以上 | 22 | 22 | 0 [0, 0] |
| validation | heading P95（clip 平均） | 17.00394° | 17.00394° | 0 [0, 0] |
| 最終test（11 clip） | mesh 可用率 | 98.67530% | 99.09695% | +0.42165 pp [+0.18366, +0.68577] |
| 最終test | 消失区間 | 57 | 24 | −33 [−48, −19] |
| 最終test | 強い参照との差が135°以上 | 6 | 6 | 0 [0, 0] |
| 最終test | heading P95（clip 平均） | 18.00035° | 18.00035° | 0 [0, 0] |

両 split で消失側が改善し、向きと全副指標は非劣性。基準との比較で固定点の再投影 P95 は validation で11.76937→11.76173 px、最終test で11.29381→11.29273 px。それ以外の副指標の差は0だった。 [E014 validation 採点](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E014/report.json) · [E015 validation 採点](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E015/report.json) · [最終test 採点](../../runs/run-i3277-gvhmr-local-refit-g90f45/test/report.json)

**E008 との関係。** E008 は validation で90行を回収し（E005 の68行と E007 の22行）、回収行ごとの結果は個別の方式と一致した。E011 で独立再現。E014 と E008 の主指標は全て同値で、出力が変わったのは65行のみ、残り36,315行はバイト一致し、新規棄却は0。共通の弱い参照3,454行で、誤差が90°以上は76→53行、135°以上は24→13行。E014 の映像確認では局所再配置した5区間で改善、悪化0。E008 と G90F45 を直接組にした固定点再投影 P95 の差は −0.01310 px（95%区間 [−0.03386, +0.00039]）。 [E008 採点](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E008/report.json) · [E011 の再現](../../research/meiji-player-gap-heading/experiments/E011.md) · [E008 との直接比較](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E014/versus-E008.json) · [映像の判定](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E014/q5-verdicts.csv)

**E015 の独立再現。** 別の worker が参照・基準・候補・無効対照を再生成。全指標、採否、clip 別の値と置換65行の集合が E014 と一致した。参照・基準は E002、候補は E014、無効対照は E011 の E008 と、各11 NPZ の SHA-256 が一致。置換5区間の映像では4区間が候補と整合し、1区間は判別不能、悪化0だった。 [再現結果](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E015/comparison.json) · [各 NPZ の照合](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E015/npz-sha256.csv) · [映像の独立判定](../../research/meiji-player-gap-heading/experiments/E015.md#映像による独立の判定)

**最終test。** `98187680048e4ab98b3ede6ba7e6b50c6e5f81ca` で事前登録した G90F45 だけを2026-12-03に1回採点した。30,120 player-frame のうち127行を回収し、基準から失った行は0だった。基準と候補で mesh が有効で保存配列の値が変わった20行には強い参照がない。弱い参照で共通の2,230行のうち、90°以上は31→27行、135°以上は13→12行だった。行の集計は参考値で、採否には上表を使った。 [事前登録の固定版](https://github.com/Motoki0705/tennis-lab/blob/98187680048e4ab98b3ede6ba7e6b50c6e5f81ca/knowledge/research/meiji-player-gap-heading/state.md#最終testの事前登録) · [最終test の記録](../../research/meiji-player-gap-heading/experiments/E014.md#最終test2026-12-03) · [行単位の集計](../../runs/run-i3277-gvhmr-local-refit-g90f45/test/run/describe.json)

## 解釈と限界

採用を支えた主指標の改善は E008 が担う消失側にあった。向き側の上積みは合意した主指標の外（弱い参照と映像）でのみ観測された。validation では R02 が再投影ゲートで戻り、R22 は旋回条件で除外された。旋回条件は validation の映像に合わせて設計した。最終testでは E008 単独の対照や局所再配置を識別する診断がなく、変化した20行を処理ごとに帰属できない。強い参照にも符号の誤りを含むことは E012 で確認した。 [E014 の解釈](../../research/meiji-player-gap-heading/experiments/E014.md#解釈) · [参照の品質確認](000188-run-i3277-reference-signed-heading-flip.md)

E015 は、trace に保存した最終回転と向きが局所再配置前の値を持つ不一致も指摘した。この run の採点は組立後の出力を用いた。PR #3404 で trace を直し、取り込んだ HEAD で validation の候補・基準の NPZ が E015 と各11/11で一致した。 [E015 の記録](../../research/meiji-player-gap-heading/experiments/E015.md) · [取り込み #3403](https://github.com/Motoki0705/tennis-lab/issues/3403)

## 保存した証拠

実行時の採点 JSON、receipt、設定とコマンドを原文で保存した。最終test の `report.json` の SHA-256 は `1496a490a9852e51e1574f5f254c5ef60306748247a2812e5a08933b5c1647e6`。`artifacts` の各出力先はメイン checkout からの相対パス。NPZ は元の出力先に置き、validation の所在と SHA-256 は receipt と独立再現の比較表、最終test は実行時の一覧に記録した。計測は CPU replay と採点で、TensorBoard は対象外。 [validation の候補 receipt](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E014/candidate/receipt.json) · [最終test の出力 SHA-256](../../runs/run-i3277-gvhmr-local-refit-g90f45/test/run/outputs-sha256.txt)

実行スクリプト内のパスは当時の構成を指す。最終test は事前登録と同じ完全 commit の候補 checkout を要求する。配置の差分は実験版の `src/` を固定評価commitとの差として記録した。 [E015 の実行スクリプト](../../runs/run-i3277-gvhmr-local-refit-g90f45/validation/E015/reproduce.sh) · [最終test の実行スクリプト](../../runs/run-i3277-gvhmr-local-refit-g90f45/test/run/run-final-test.sh) · [配置の差分](../../runs/run-i3277-gvhmr-local-refit-g90f45/placement-source.patch)
