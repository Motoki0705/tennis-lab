# 担当：子Issue #2859「S0–S3とB0–R2を固定入力で比較し、採用候補を記録する」

## 土台と前提

- 最新のmainから始める。子 #2857（PR #2823：replay・stage trace・評価部品）と子 #2858（PR #2825：向きの時間項とsolverの比較条件）は、どちらもmainにマージ済み。
- 診断の記録は PR #2829（branch `codex/parent-2742-issue-2742-diagnostics`、HEAD `b37dbe3e6681af4a618d2c93638965ca2e24aa92`、`knowledge/runs/run-meiji-body-placement-diagnosis/`）。親CLIの修正（#2877）待ちで、まだmainに入っていない。必要なファイルは `git show b37dbe3e:<path>` で読む。記録の再現scriptからこのcommitを参照する場合は、mainに入った後のパスを使えるよう親に相談する。固定入力のmanifest・split・代表窓・費用の実測はそこにある。全69本のS0 traceは `.claude/worktrees/parent-2742-issue-2742-primary/outputs/body-placement-study/s0-69/` にある（読み取り専用）。
- 比較条件は `TemporalPlacementConfig` の `orientation_mode`・`orientation_weight`（B0/B1/B2/R1/R2）と、`solver_method`・`max_nfev`・`window_*`（S0–S3）で切り替える。replayでは、v5の保存設定にないfieldを明示overrideで与える（`PlacementClip.config` が要求する）。
- 費用は `solver_effort` の `work.totals`（短窓・再試行・境界診断の評価を含む）を使う。旧保存版の計数とは混ぜない。

## 幾何参照headingの採点maskについて（#2871との順序）

- 注釈なしの向き評価で使う採点maskは、別の子 #2871 が、比較の結果を見ずに固定する。このIssueでは採点maskを自分で決めたり、結果を見て変えたりしない。
- そのため、作業を2つのターンに分ける。
  - **ターン1**：採点maskを使わない部分をすべて行う（下記）。終わったら `needs_parent` を返し、「#2871の採点maskの固定を待つ」と書く。
  - **ターン2**：#2871がマージされたら親が再開する。固定maskで参照headingとの一致を採点し、validationで採否基準を確定してから、testを1回だけ評価する。

## 比較の設計（ターン1の最初に固定してcommitする）

結果を見る前に、次をknowledgeのrun README（例 `knowledge/runs/run-meiji-body-placement-sbr-comparison/`）に書いてcommitし、そのcommitを報告する。

1. **S軸（S0–S3）**：長区間の失敗を回復できるか、新たな棄却を生まないかを見る。
   - 全69本で S0–S3 を実行する（費用はS0 69本で約30 CPU分。S2は約2.7倍の見込み）。回復した区間と、新たに棄却された区間を、player-frameと時刻で表にする。12 m/s棄却とmesh再投影（40 px）による棄却の増減、境界の指標も出す。
   - **同予算の対照**：S2/S3の `work.totals`（残差評価数）またはCPU時間に合わせた、上限を上げただけの一括solve（S1系）を置く。どちらの予算で揃えるかを先に決める。
   - clip_016は診断用だが、S軸の主要な対象として個別に報告する。
2. **B/R軸（B0/B1/B2/R1/R2）**：位置の項と自由度を固定し、向きの時間項の対象（補正yaw／最終回転）と強度を2×2で読む。
   - 固定validation 4本で係数を選ぶ。係数の候補と選び方（下の指標の優先順位、許容幅）を先に固定する。
   - 指標（注釈なし）：
     - 急変数：同一segment内で、最終rootの隣接SO(3)角が45°以上の行。測定の胸郭・骨盤・顔の参照がそれぞれ18°未満しか動いていない行（支持のない急変）と、支持のある行に分ける。
     - 最終回転の角速度・角加速度の分布（court z成分と水平成分）。
     - **本物の旋回とスイングの保存**：旋回候補（clip_065 ID 0 f213–225、clip_001 ID 0 f353–365）で、配置meshの胸郭方向の回転量が、測定の胸郭の回転量にどれだけ追従するか。スイング候補（clip_050 ID 2 f726、clip_000 ID 6 f140）で、手首速度と胴体の向きの変化。時間項を強めて本物の動きを消していないかを確かめる。
     - coverageと棄却の増減、fitに使っていないカメラへの再投影、費用。
     - 参照headingとの一致はターン2で採点する。
   - 代表の急変候補：clip_008 ID 4 f523→524、clip_064 ID 4 f1018→1019（clip_064は診断用。test集計に入れない）。
3. **組合せ**：採用候補のSとRを2×2（S0/S採用 × B0/R採用）で確認する。
4. **splitの扱い**：係数・許容幅・採否基準はvalidationだけで決める。testは基準を固定した後に1回だけ評価する。clip_016・clip_064は診断用で、test集計から外す。

## 動画（ユーザーは品質を動画で確かめる）

- 代表場面（急変候補、旋回、スイング、clip_016の欠測境界）で、条件を並べた4視点の比較動画を作る。B0と採用候補の最終回転を同じ画面で比べられるようにする。記録PR #2829 の `render_diagnostics.py` を土台にしてよい。
- Blender exportの頂点補間でmeshが潰れる現象（例 clip_024 P1 f229）は、#2743が扱う表示段の問題。配置の誤りとして数えない。

## 記録とPR

- 比較の実行と集計のscriptは `knowledge/runs/<run>[local path]` に置き、srcには置かない。記録専用PRの本文に `Closes #2859` と `Refs #2742` を書き、`## 実行証拠` 節を [workers.md](.claude/skills/parent-session/references/workers.md#ナレッジ記録prの作成) の形式で置く。
- 比較に必要な再利用可能な部品（評価指標など）がsrcに足りない場合は、srcを変更せずに `needs_parent` で返す。親が別の子に分ける。
- 1分以上かかるCPU処理は `parent.local_jobs start` で起動し、`kind: "local"` で待つ。GPUは使わない。
- 全条件のconfig、コードと入力のSHA、指標、時間、失敗を記録する。

## ターン1の引渡し

設計のcommit、S軸の結果表（全69本、同予算の対照を含む）、B/R軸のvalidationでの非heading指標の表、動画の途中経過を報告し、`needs_parent`（#2871の採点maskを待つ）を返す。
## 共通の前提（親Basilの合意）

親Issue #2742 の本文が全体の設計の正本、担当の子Issueの本文が作業範囲と受入条件の正本。両方を全部読むこと。親の合意で本文から変えた点は次のとおり。

- **評価用の注釈は作らない。** 人手もAIも、向きラベルや評価専用の手修正2D点を作らない。人間の発言：「注釈を作るのは難しいので、注釈なしで早速進めてください。」
  - 独立な根拠は次で代替する：合成GTでの検証、可能な範囲でfitから除外したカメラへの再投影、coverageと回復・悪化の表、4視点の比較動画。
  - 実映像での向きの真の精度は主張せず、その限界を記録する。
  - 診断のために目視で確認してよい。ただし結果は「目視所見」と明記し、評価の正解ラベルに使わない。
- 採用条件を満たす方式は、最後にpipelineの既定へ切り替える（別PR、後のターン）。既存meiji_4cam 69本のSceneResultは再出力しない。
- 区切りごとに親がIssueへ短報と比較動画を出す。ユーザーは品質を動画で確かめたい。
- trackingは #2446 の出力に固定する。#2749（clip内ID）と #2743（Scene後段の平滑化・補完）は範囲外。#2743とは、replay・回転trace・幾何参照headingを #2742 側で作って共有し、temporal.py・mesh_placement.py・placement設定は #2742 が変更する分担で合意済み。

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
