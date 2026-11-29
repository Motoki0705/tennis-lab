# 担当：子Issue #2871「幾何参照headingの出力契約を後段処理の要件に合わせて拡張し、採点maskを固定する」

## 土台

- 最新のmain（`b6e0d282b`）から始める。PR #2823（子 #2857：replay・stage trace・評価部品）はmainにマージ済み（merge commit `15011692d`）。worktreeは親がmainから用意した。
- PRのbaseはmain。本文の先頭に `Closes #2871` と `Refs #2742` を書く。
- 既存の部品（`src/tennis_scene/evaluation/body_placement/`、特に `stages.py` の `face_signed_heading`・`torso_direction` とREADMEのtrace契約）を拡張する。同じ規則を2か所に書かない。#2823のbasic列（`observed_pelvis_xy`、`observed_chest_xy`、`geometry_heading_xy` など）の意味は変えない。変える必要があれば理由を書いて `needs_parent` で返す。

## #2743（Sadie）の要件（受入条件の正本は #2871 本文）

1. 正面軸は、SMPLのbody座標とrendererの正面定義に合わせる。court上方向まわりの2π周期の角度で出す。肩・腰の無向の軸だけで正面を決めない。
2. 腰の線に由来する値と肩の線に由来する値を、顔で符号を決めたうえで別の列にし、合成値と区別する。スイング中は肩と腰が大きくずれるため。
3. frameごとの品質列：支持view数、使った顔keypointとそのconfidence、腰・肩の線の水平長（退化の判定）、判定不能の理由コード。判定不能はNaNと理由で返し、前後のframeから埋めない。
4. 2D poseの左右取り違えが疑われる時刻（左右を入れ替えると再投影が良くなる等）を、別のフラグで出す。参照headingの誤反転と、推定の誤反転を区別するため。判定の規則・閾値はREADMEに書く。
5. 元のframe番号とtimestamp、raw player ID、body segment IDをキーにして、R_finalと同じ行で結合できるようにする。

## 採点maskの固定

- #2859（S0–S3とB0–R2の比較）と #2743 の評価が共通に使う採点maskを、READMEに規則として固定する。比較の結果を見る前に固定し、固定したcommitを報告する。
- #2743のD0は両眼も使う条件。これを支持率の感度分析として併記する。
- #2743のD0の見積り（v5のval 11 clip・36,380 player-frame）：体幹の無向軸94.87%、顔で前後を決定87.95%、強い支持（4視点相当）78.45%。強い共通点での最終headingとの差は中央値4.59°、P95 17.45°。#2823 HEAD 3f81fdaの `face_signed_heading` をD0へ適用した結果、#2823側33,376行、D0側31,995行、共通31,742行で、差はmaskの規則だけだった。同じval 11 clipで、拡張後の支持率と、判定不能の理由の内訳を出して照合する。

## 実データの確認と動画

- 固定multiview-v5のval 11 clipで、上の支持率・理由コード別の件数・最終headingとの差の表を作る。全69本のtraceは `.claude/worktrees/parent-2742-issue-2742-primary/outputs/body-placement-study/s0-69/clip_*[local path]` にある（読み取り専用）。必要なら再生成する。
- 代表例：clip_012の奥側の選手。近い視点の2D観測が途切れた時刻に、正面が157°変化した。この区間の4視点の比較動画を作り、新しい列（腰・肩別の角度、品質、左右取り違えのフラグ）を並べて表示する。既存の描画部品（記録PR #2829（branch `codex/parent-2742-issue-2742-diagnostics`、`knowledge/runs/run-meiji-body-placement-diagnosis/`）の `render_diagnostics.py`）を使ってよい。
- ±π境界の数値上の跳び（#2743で252件）は、物理的な反転として数えないことをテストで保証する。

## 対象外

- 条件間の比較（#2859）、solver条件（#2858）。
- Blender exportの頂点補間による表示の崩れ（clip_024 P1 f229など）。#2743が扱う表示段の問題。

## 引渡し

- 合成テスト：wrapとq→−qを反転と数えない、判定不能のNaNと理由コード、左右入替えのフラグ、結合キー、腰・肩別の符号付け。
- ローカル検証とpre-commitを通してcommit・pushし、ready PRを作る。PR番号・完全なHEAD・採点maskを固定したcommit・val 11 clipの照合表を報告し、PR CI完了前に `state: "done"` を返す。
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
