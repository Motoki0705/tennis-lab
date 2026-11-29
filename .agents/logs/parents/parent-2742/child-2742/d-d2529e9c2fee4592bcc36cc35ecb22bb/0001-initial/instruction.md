## 共通の前提（親Basilの合意）

担当Issue #2742 の本文が設計の正本。本文を全部読むこと。親の合意で本文から変えた点は次のとおり。

- **評価用の注釈は作らない。** 人手もAIも、向きラベルや評価専用の手修正2D点を作らない。人間の発言：「注釈を作るのは難しいので、注釈なしで早速進めてください。」
  - 独立な根拠は次で代替する：合成GTでの検証、可能な範囲でfitから除外したカメラへの再投影、coverageと回復・悪化の表、4視点の比較動画。
  - 実映像での向きの真の精度は主張せず、その限界を記録する。
  - 診断のために目視で確認してよい。ただし結果は「目視所見」と明記し、評価の正解ラベルに使わない。
- 採用条件を満たす方式は、最後にpipelineの既定へ切り替える（別PR、後のターン）。既存meiji_4cam 69本のSceneResultは再出力しない。
- 区切りごとに親がIssueへ短報と比較動画を出す。ユーザーは品質を動画で確かめたい。
- trackingは #2446 の出力に固定する。#2749（clip内ID）と #2743（Scene後段の平滑化・補完）は範囲外。#2743とは、replay・回転traceを #2742 側で作って共有し、temporal.py・mesh_placement.py・placement設定は #2742 が変更する、という分担を親が調整中。

## 固定入力（読み取り専用。既存の版は書き換えない）

- **正本はmeiji_4camの公開ベンチマーク `multiview-v5`**：`[local path]`
  - 各clipの `videos/video_000/clips/clip_XXX/` に、`clip.json`、`media/camN.mp4`、`scene/`（`scene.json`、`components/{multiview_scene_inputs,body_view_selection,hmr2_features,gvhmr,body_placement,scene_assembly,event_detection}`、`exports/`）がある。版の一覧は `benchmarks/README.md` にある。
  - 人物の配列はmultiview-v1（#2446、実行HEAD `01421ac96bbf9472258a930d42c8688c1d546ae0`）と同じはず。v2以降はボールとイベントと選手同一性だけを変えている。v5を使う前に、`sha256sum -c SHA256SUMS` とmanifestで人物componentの同一性を確かめ、比較結果には版名とmanifestのSHA-256を記録する。
  - 版間でhard linkを共有しているので、ファイルを変更しない。replayの出力は自分のworktreeのoutputsに書く。
  - #2743（Sadie）も同じmultiview-v5のbody_placementキャッシュを基準E0に使う。
- **split**：v5のmanifest `splits` は、multiview-v3の47/11/11固定分割（seed 42、pinned test clipsを含む）を保持している。
  - #2742のvalidation・testは、このval 11本・test 11本から選び、結果を見る前に固定する。
  - Issueでは、原因探索に使ったclip_016・clip_064を「未知のtest」と呼ばない。clip_064は既存splitではpinned testなので、#2742では診断用として扱い、test集計から外したことを明記する。
- 元の作業出力（multiview-v1の生成元）：`[local path]`。記録は `knowledge/runs/run-meiji-multiview-scene/`（README・run.json・repro.sh・verified-scenes.json・render_bodies.py）。ベンチマークに不足がある場合だけ参照する。

上流のニューラル推論（検出・pose・HMR2・GVHMR）は再実行しない。保存済みキャッシュからのCPU replayを基本とする。初回の計算予算は、Issue本文どおり全軸合計でCPU 8時間・GPU 4時間まで。

## 守ること

- 静かなフォールバックを禁止する。方式・係数は明示的な列挙と検証で選び、不正値は拒否する。
- 一度限りの実験進行用controllerや集計scriptはsrcに常設しない。再現用scriptはknowledgeのrunに置く。再利用する部品はテスト付きでsrc（またはtests/benchmarks）に置く。
- 命名は機能・方式が伝わるものにし、Issue番号を実装名に使わない。
- 独立した目的の変更は別PRに分ける。
- 1分以上かかるCPU処理（69本のreplay・集計・描画、全体pytest、mypy）は `parent.local_jobs start` で起動し、`waiting: local` を宣言する。
# #2742 solver担当：配置solverへ比較条件を実装する

あなたは#2742の補助担当（solver）。統合担当（primary）は並行して、CPU replay・回転trace・評価部品を作っている。primaryのdraft PRができたら、親が番号を伝える。後のターンでは、F1・F2・O1の実装も担当する予定。

## このターンで行うこと

配置solverに、Issueの比較条件を明示的な設定として実装する。**既定の挙動（B0/S0）は変えない。** 設定の唯一の入口は `configs/pipeline.yaml` の `player_reconstruction.placement`。

1. **失敗時の数値診断**
   - `fit_temporal_placement` が失敗（非収束・非有限）したときも、次を保存する：区間長、変数数、joint支持の分布、初期・最終cost、nfev/njev、optimality、status/message、非有限値の有無、ftol/xtol/gtol、実効的な正規化。
   - これを `body_placement` のmetadataまで伝える。成功時の既存の診断と形を対応させる。
2. **向きの時間項（B/R軸）**
   - 位置と向きの時間項の係数を分離する。位置は0.05で固定する。
   - B1：明示的なoff。epsilonを「off」と呼ばず、config検証も明示的に行う。
   - B2：向きの係数を4倍にする。
   - R1/R2：合成後のR_finalにSO(3)角加速度項を置く。
     - `ω[t] = vee(Log(R[t+1] R[t]^T)) / dt`
     - `α[t] = (ω[t] − ω[t−1]) / dt`
     - 有効なtripletで平均し、現行と同じ係数・sigma・1/2係数を使う。
   - 最適化変数は `ψ, q` のまま変えない。
   - Jacobian：現行は解析的な疎Jacobian。R1でも正しく与え、数値微分と照合する。
   - SO(3) logの0とπの近くでの数値安定性を確かめる。π近くの事例数と収束失敗を記録する。
   - court z成分と水平成分の角加速度を、診断として出力する。
3. **solver方式（S軸）**
   - S1：区間一括fitのまま、評価上限を800にする。
   - S2：重複する短窓のblock更新で初期化し、共通の全区間solveで仕上げる。
     - `q, ψ` の列は1本を共有する。更新窓の外側は固定し、halo 2frameを置く。
     - 分母は元の支持区間の係数を保ち、窓ごとに正規化し直さない。
     - 初期値：窓長2秒、重複0.5秒、各solveの上限200。
   - S3（`whole_then_window`）：S0が失敗した区間だけをS2で1回再試行する。初回と再試行の結果・理由・費用を両方残す。
   - S4は実装しない（条件付きの条件のため）。
   - 費用を記録する：wall time、nfev/njev、Σ(窓frame数×評価回数)、走査・再試行・境界処理。
   - 局所solveの成功、最終の全区間status、validityを分けて保存する。最終系列にroot速度・heading・meshの判定を再適用する。
4. **合成検証**（Issueの「最小の合成検証」の1–3と、関係する4–6）
   - 純yawの系列で、R1の項が現行のyaw項と一致する。
   - `+179°→−179°` と `q→−q` を反転として検出しない。
   - source rootだけに一時的な180度の誤りを入れたとき、補正角と最終回転のどちらを平滑化したかで結果を説明できる。
   - S2がS0と同じ目的関数を最適化している（全体costの一致と境界残差）。
5. **実データでの確認**：clip_016 f0–1005（ユーザー診断にある長区間失敗の例）を使う。
   - S0の失敗を再現する。
   - 失敗時の診断から、原因を調べる：上限不足、初期値、重み、区間長、conditioning。
   - S1–S3の予備結果を報告する。最終の比較はprimaryの評価部品で行う。
   - primaryのreplay部品が届くまでは、clip_016を読む最小限のローカルscriptを使う。このscriptはsrcに常設しない。

## 成果とPR

- solver条件の実装PRを1本作る（実装・テスト・README）。
- motion_alignment/README.mdを、新しい設定と診断に合わせて更新する。
- ready PRを作り、PR番号・完全なHEAD・検証結果を報告して `done` を返す。

## 最終報告に書くこと

- 実装した条件と設定名
- 合成検証の結果
- clip_016の失敗原因についての所見と、S1–S3の予備結果
- 未実施の事項と残課題
