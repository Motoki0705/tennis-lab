---
id: run-i3113-meiji-v6-quality-audit
type: run
task: tennis_scene
sequence: 181
recorded_at: '2026-12-02'
title: 明治4カメラ multiview-v6 公開版の品質監査
issue: 2882
provider: codex
date: '2026-12-02'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/video_000
  baseline: multiview-v5
  benchmark: multiview-v6
  tracking: T2
  placement_profile: s1-b0
  player_reconstruction.placement.max_nfev: 800
  placement_solver_method: whole
  placement_orientation_mode: correction_yaw
  placement_orientation_temporal_term: default
  ball_observations: C
  player_motion_postprocessing: raw_mask
  player_identity_linking: match_default
metrics:
  clips: 69
  frames: 46228
  split_clips: {train: 47, val: 11, test: 11}
  events: {count: 620, mismatches: 0}
  v5_identical_ball_arrays: {count: 345, denominator: 345}
  four_measured:
    all_frames:
      v5: {count: 43726, denominator: 46228, rate: 0.9458769576879813}
      v6: {count: 45878, denominator: 46228, rate: 0.9924288310115081}
    four_confirmed_in_2d:
      v5: {count: 4385, denominator: 6811, rate: 0.6438114814271032}
      v6: {count: 6537, denominator: 6811, rate: 0.9597709587432095}
  all_four_placed:
    v5: {count: 41949, denominator: 46228, rate: 0.9074370511378386}
    v6: {count: 44996, denominator: 46228, rate: 0.9733494851605088}
  missing_mesh_rows:
    v5: {count: 4534, denominator: 184912, rate: 0.024519771567015663}
    v6: {count: 1351, denominator: 184912, rate: 0.007306178073894609}
  missing_mesh_gap_frames:
    v5: {count: 331, max: 1007}
    v6: {count: 330, max: 62}
  body_flip_proxy:
    v5: {count: 0, denominator: 179909, rate: 0.0}
    v6: {count: 0, denominator: 183082, rate: 0.0}
  reprojection_px:
    v5: {count: 180968, p95: 17.582293701171874}
    v6: {count: 184176, p95: 17.64408588409424}
  position_delta_m: {count: 179216, p95: 0.0000030687705531178976, max: 0.16151002997150918}
  physical_heading_delta_deg: {count: 178619, p95: 0.00016392454008030602, max: 94.46403244529915}
  identity_linkage:
    accepted_link_accuracy: {count: 271, denominator: 271, rate: 1.0}
    accepted_gt_coverage: {count: 271, denominator: 271, rate: 1.0}
    pair_precision: {count: 9047, denominator: 9047, rate: 1.0}
    pair_recall: {count: 9047, denominator: 9047, rate: 1.0}
    gt_status: {accepted: 271, mixed_track: 2, unresolved: 3, new_identity: 0, denominator: 276}
  unattributed_placed_rows:
    v5: {count: 0, denominator: 180378}
    v6: {count: 1970, denominator: 183561}
  readback:
    denominator: 69
    load_scene_result: 69
    MeijiBenchmark: 69
    Annotations.from_scene: 69
    load_player_identity_sidecars: 69
    HitterScene: 69
repro:
  commit: 455ef5c0850ff2efe90a12d3ea98b304d4d88892
  command: |-
    export PYTHONPATH="$PWD"
    export CUDA_VISIBLE_DEVICES=''
    .venv/bin/python -B knowledge/runs/run-i3113-meiji-v6-quality-audit/audit.py \
      --v5-manifest "$V5/manifest.json" --manifest "$V6/manifest.json" \
      --v5-tracking "$V5_TRACKING" --confirmed-2d "$CONFIRMED_2D" --auto-sidecars "$AUTO" \
      --manifest-sha256 "$V6_SHA" --output outputs/meiji-v6-quality-audit
artifacts:
  run_dir: knowledge/runs/run-i3113-meiji-v6-quality-audit
  readme: knowledge/runs/run-i3113-meiji-v6-quality-audit/README.md
  audit: knowledge/runs/run-i3113-meiji-v6-quality-audit/quality-audit.json
  publish_verification: knowledge/runs/run-i3113-meiji-v6-quality-audit/publish-verification.json
parents:
- run-i2749-multiview-tracking-ablation
- run-i2746-cross-clip-player-id-ablation
- run-meiji-body-placement-sbr-comparison
relations:
- to: run-meiji-v5-identity-attribution-audit
  rel: related
  note: 比較元 v5 のペア・サーブ試行・打球への帰属の監査。
- to: run-meiji-ball-selector-comparison
  rel: related
  note: ボールの現行 C を維持した判断の根拠。
- to: run-meiji-player-motion-ablation
  rel: related
  note: 身体の後段補正で向き A0 と欠落補完なしを選んだ根拠。
---

## 公開版の固定と読み戻し

明治4カメラの全69クリップ・46,228フレームを、T2 追跡、S1 の一括配置と既定の向きの時間項（`s1-b0`）、後段補正なしの raw mask で公開した。ボールは現行 C、自動連結は `match_default` を採用した。公開は PR #3156 のマージ commit `455ef5c0850ff2efe90a12d3ea98b304d4d88892`。身体各段は `73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02` の成果物を再利用し、公開時に計算した実行キーが作業ストアの `place.json` と69/69本で一致した。 [公開照合記録](../../runs/run-i3113-meiji-v6-quality-audit/publish-verification.json)

| 照合対象 | SHA-256 |
| --- | --- |
| v5 `manifest.json` | `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| v6 `manifest.json` | `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955` |
| v6 `SHA256SUMS` | `f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4` |
| `match_default/player_identity_links.json` | `1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10` |
| 公開版 `quality-audit.json` | `81e0a1949801b87d28f61c14f05dd3b4ba45793b8e8434aef9d0e58ed9967e54` |

公開の初回は `built`、同じ入力での2回目は `verified`。公開時の `sha256sum -c` は14,958項目で不一致0だった。規模は manifest を含め14,959ファイル、93,419,270,250バイト。公開前後で v4・v5 の manifest と `SHA256SUMS` の SHA-256 が全4件で一致した。

train・val・test の47・11・11本と620イベントを維持した。イベントの照合は不一致0件、ボールの全345配列は v5 とバイト一致し、外れ値・連続性も同一。`load_scene_result`、`MeijiBenchmark`、`Annotations.from_scene`、`load_player_identity_sidecars`、`HitterScene` の読み戻しはそれぞれ69/69本で通過した。

再現時は `V5` と `V6` に `data/tennis_multiview/processed/meiji_4cam/benchmarks/` 下の各版を指定する。`V6_SHA` は表の公開 manifest の SHA-256、`AUTO` は同じ SHA-256 に対応する `benchmarks/multiview-v6-identity/$V6_SHA/match_default/`。`V5_TRACKING` と `CONFIRMED_2D` にはそれぞれ v5 の旧追跡ストアと #2749 の固定2D注釈を指定する。 [実行手順と指標の定義](../../runs/run-i3113-meiji-v6-quality-audit/README.md)

## 品質差分の観測

| 指標 | v5 | v6 |
| --- | ---: | ---: |
| 4人実測（全元フレーム） | 43,726/46,228（94.59%） | 45,878/46,228（99.24%） |
| 4人実測（2Dで4人を確認した元フレーム） | 4,385/6,811（64.38%） | 6,537/6,811（95.98%） |
| 4人配置済みメッシュ | 41,949/46,228（90.74%） | 44,996/46,228（97.33%） |
| メッシュ欠落 | 4,534/184,912行（2.45%） | 1,351/184,912行（0.73%） |
| 最長欠落 | 1,007フレーム（331区間中） | 62フレーム（330区間中） |
| 反転の代理指標 | 0/179,909ペア | 0/183,082ペア |
| 胴体の最大再投影残差の p95 | 17.58 px（180,968行） | 17.64 px（184,176行） |

4人実測は同時に4トラックが実測だった元フレームを数える。独立2D確認は33本の6,887フレームで行われ、そのうち4人が確認された6,811フレームを2つ目の実測率の分母とした。配置の欠落は `player_smpl_valid` が偽のローカルトラック行を数え、欠落区間にはクリップの両端も含めた。再投影残差は root が有効な行の胴体の最大誤差で、非有限値の番兵に当たる行は両版とも0件だった。

両版で同じ元フレーム・同じ GT ID が一意に対応し、各量が有効な行では、位置差は179,216件で p95 約3.07 µm、最大0.162 m。身体正面の向きの差は178,619件で p95 0.000164°、最大94.46°だった。split 別・クリップ別の内訳は監査 JSON に収録した。 [監査結果](../../runs/run-i3113-meiji-v6-quality-audit/quality-audit.json)

## 独立4視点 GT と自動連結の照合

#2746 の GT を T2 の選手枠へ対応付け、ID が決まらない区間を同期4視点で独立に確認した GT を使った。`match_default` は公開 manifest に結び付く全69本の追跡参照を採用した。確定 GT の271件すべてに Auto の対応があり、全体で一つの ID 置換を求めた後の一致は271/271件だった。確定 GT を持つ異クリップ間の組では適合率・再現率とも9,047/9,047で、誤結合・未結合は0件だった。 [独立判定の来歴](../../runs/run-i3114-meiji-t2-identity-review/README.md)

GT 全276トラックの内訳は確定271、混合2、保留3、新規 ID 0。Auto は276件をすべて確定扱いとした。混合2件はいずれも `clip_062` にあり、GT に記録した区間ごとの ID 変化を単一の Auto ID が表せない。混合・保留の5件は確定 GT の正解率とペア評価の対象外。#2746 の v5 E7 と v6 の T2 は dev/test とも確定 GT 上のペア F1 が1.000だった。v5 E7 はキーポイント crop と分割別の初期化、v6 は検出 box と時系列順のウォームアップを使い、確定 GT の分母も異なる。 [#2746 の比較条件](../../runs/run-i2746-cross-clip-player-id-ablation/README.md)

v6 の配置済み183,561行のうち1,970行に GT ID が付かなかった。内訳は `clip_013` が466/1,860行、`clip_054` が751/3,049行、`clip_056` が751/3,037行、`clip_062` が2/1,688行。#2748 の選手別統計では、この行を「ID 未解決」として分母から外す方針。 [下流の統計抽出](https://github.com/Motoki0705/tennis-lab/issues/2748)

## 比較動画

69本から4本を描画した。左の v5 と右の v6 に同じ元フレームの4視点を並べ、実測関節・配置 root の投影とコート上面図を示す。色はフレームごとの GT ID、矢印は配置された身体の正面、`mix` と `?` は混合と帰属保留を示す。元動画の3フレームおきに描画した動画はリポジトリ外の監査出力 `comparison/` に保存している。

| 動画（描画フレーム数／元フレーム数） | 比較箇所 | 公開版の動画 SHA-256 |
| --- | --- | --- |
| `clip_013_v5-v6.mp4`（157/469） | 4人実測 198→467/469。GT ID が付かない配置466行。 | `e67c464c7d219f03252b1e6f04cef1f1cc4571056ea34b0cbf9a67b16b68f12f` |
| `clip_014_v5-v6.mp4`（155/463） | 4人実測 255→463/463、最長欠落210→3フレーム。 | `39d220a85df54e2f719bcfa771ac72c08e18ffeb183d964b1ec407c94b121696` |
| `clip_049_v5-v6.mp4`（374/1,120） | 位置差 p95 がクリップ別で最大の約34.0 mm（4,214件）。 | `3e0c45bcc4fe7ac9df64805deef8a6d55ef233fb59d5e1275d424ba1e1bb7ec2` |
| `clip_062_v5-v6.mp4`（144/430） | GT の混合2トラック。2Dで4人を確認した157フレームのうち、4人実測は0→135。 | `68b1498765f3725a2dbad560ae007ae135d97dd8f3511a148681491e48c2f4e7` |

作業ストア版（PR #3156）と公開版の監査 JSON の差は、v6 manifest と Auto リンクの SHA-256、および `clip_013`・`clip_014`・`clip_049` の動画の SHA-256 の5項目だった。Auto リンクは結び付け先の manifest が変わった。3本とも復号後のフレーム数は版間で一致し、差が最大だった `clip_014` の最終描画フレームでも選手ラベル・色・投影点・上面図の位置と矢印が一致した。背景の点状の画素差は凍結済みの v5 側パネルにも同程度に見られ、符号化の非決定性による差と判断した。

## 解釈と限界

改善は主に、新たに実測・配置された行で4人が揃うフレームが増え、欠落区間が短くなった点に現れた。両版に共通する有効な位置の差は p95 で約3 µm に収まった。観測の回復は T2 の効果と整合する。公開版は追跡と配置を併せて変更した比較のため、それぞれの寄与は未測定。

反転の代理指標では、有効な隣接フレーム対で正面の最短角距離が120°を超えた件数が両版とも0だった。再投影 p95 は約0.06 px 上昇し、版ごとに有効行の集合が異なる。身体向きの独立ラベルによる精度確認は未実施で、比較動画で確認できる範囲は4本に限られる。

`summary_impact: updated`。公開版を #2748 の標準入力に採用する判断に合わせ、標準 pipeline 節から公開版の監査を参照できるようにした。
