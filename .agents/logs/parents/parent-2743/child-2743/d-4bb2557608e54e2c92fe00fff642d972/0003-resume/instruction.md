# #2743 ターン2（primary）: 表示経路の追加診断とD0の記録PR

D0の報告を受け入れた。次の2つを行う。src は変更しない。player_motion_refinement の実装は別担当（impl）が行うので触れない。

## 1. 表示経路の追加診断（D0の消失⑥・急変の表示要因）

利用者は描画結果を見て「向きの急変」「人物の一瞬の消失」を指摘した可能性が高い。保存値では急変・短い消失が少なかったので、**表示・export段が見かけの急変や消失を作っていないか**を確かめる。

- 対象: `MultiviewSceneRenderer` / `TennisSceneRenderer._render_players_v2()`、`player_view/bundle.py::export_player_view_bundle()`、`scripts/export_blender.py` と `visualization/blender/export/bundle.py::export_blender_bundle()`（PC2、`player_max_gap_frames` の頂点補間、回転のkeyframeがあればその補間方式）、30fps前後のGVHMR sampleから元FPSへの変換。
- 確かめること:
  - D0で見つけた ±π境界252件で、描画・exportの身体が実際に回転して見えるか（yaw・Euler・quaternionを線形補間する箇所がないか、qと−qの符号反転で補間が遠回りしないか）。
  - 24件の短い欠落と12件の急変候補が、描画・Blenderでどう見えるか。既存の頂点補間が、向きの変化をまたいで身体を縮ませる・ねじる等の見かけの破綻を作らないか。
  - 描画のmaskが保存値より多くのframeを落としていないか（表示段だけで消える人物）。
- 必要なら代表例を元FPSの短い動画またはframe列で出力し、outputs配下に置いてパスを報告する。GPUやBlenderを使う場合はtraining queue経由（親が共有queueの稼働を確認済みでない場合は使わずに報告する）。

## 2. D0のknowledge記録PR

- `knowledge/runs/run-i2743-player-motion-d0/` に上の追加診断を反映し、[ナレッジ記録PRの作成](.agents/skills/parent-session/references/workers.md#ナレッジ記録prの作成) に従って記録専用PRを作る。本文に `Refs #2743`（closingは書かない）と `## 実行証拠` のJSONを置く。knowledgeのノード・summary等の規則は [knowledge-control skill](.agents/skills/knowledge-control/SKILL.md) に従う。
- D0は「人工破損用の窓抽出規則」「評価manifest」など後続が参照する固定物を含む。impl担当は評価manifestをCLI引数で受け取る設計にするので、パスとSHA-256を記録に明記する。

## 返すもの

表示経路の診断結果（見かけの急変・消失を作る箇所の有無と根拠、代表例）、記録PRの番号・完全なHEAD・実行証拠。push後はPR CIを待たずに `state: "done"` を返す。
