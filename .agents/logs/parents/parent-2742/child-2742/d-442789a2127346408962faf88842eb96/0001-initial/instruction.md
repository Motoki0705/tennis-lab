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
# #2742 統合担当（primary）Phase 1：CPU replay、段階別診断、評価基盤

あなたは#2742の統合担当。後のターンで、S0–S3・B0–R2・F/Oの比較の実行と集計、knowledge記録、既定切替PRも担当する。このターンはPhase 1。

## このターンで行うこと

1. **固定入力のmanifest**：上記multiview-v5の各clipのcomponentキャッシュとexport、元動画、body model資産について、版・SHA-256・コードSHAを固定する。v2/v3など他の版や、旧Meiji 3camのbundleを混ぜない。
2. **body_placementのCPU replay部品**：保存済みのmultiview_scene_inputs・body_view_selection・gvhmrキャッシュからbody_placementを再実行する、再利用できる部品を作る。
   - configとsolver方式を差し替えられる入口を持たせる（solver担当のbranchを積めるようにする）。
   - base HEADのコードで、S0が保存済みのbody_placement出力（validity mask・位置・理由コード）を再現するか照合する。差があれば、01421ac..baseのコード差分で説明する。
   - `tests/benchmarks/coco17_placement.py` の固定bundle replayを参考にする。
3. **欠測の再集計**：69本全体について、原因別に集計する。
   - 時刻数（4人のうち少なくとも1人がその段階で初めて欠けた時刻）と、player-frame数を別表にする。複数人物・複数理由が同時に欠けたときの分類優先順も保存する。
   - ユーザー診断の値と照合する：2502／1006／240／22／509、合計4279、4人mesh有効41949/46228、240の内訳115/125。
4. **回転のstage trace**：`trace_player_placement` を使い、同じframe・人物IDで次を保存する。
   - source回転（court基底のGVHMR root）、初期yaw、補正yaw、位置、合成後のR_final。
   - 骨盤・胸郭の方向を、三角測量3Dとmeshの両方から求めたもの。左右ラベルの整合。
   - body segment ID、segment境界、各validity（root・heading・mesh）、棄却理由。
   - 三角測量COCO17の胴体と顔keypointから前後を区別する「幾何参照heading」。正解ではなく、GVHMRと独立な観測由来の参照として扱い、顔が見えない・退化している時刻は判定不能にする。
   - #2743（Sadie）がこのtraceを後段処理の入力と基準E0に使う。player-frame単位の出力契約（列・単位・court基底・maskの意味）をREADMEに明記する。
   - SO(3)の相対角・角速度・角加速度（court z成分と水平成分）。
   - `179°→−179°` や `q→−q` のような表現上の跳びは反転と数えない。保存された `smpl_global_orient` はrenderer用の補償回転なので、単独で生のGVHMR rootとして扱わない。
5. **誤反転候補の自動抽出と原因分類**：69本から最終回転の急変を候補として抽出する。
   - 急変が初めて現れる段階を、機械的な基準で分類する：表現上のwrap、GVHMR root、local pose/twist、3D観測の左右・ID対応、配置、export/renderer、区間境界、判定不能。
   - 閾値は候補抽出用であり、誤反転の真の判定ではないと明記する。
   - 正常区間も無作為に含める。
6. **共通の評価部品**：後続の比較で共通に使う指標の計算部品を作る。
   - coverage（全時刻と、全員にbody入力・十分なjoint支持がある共通時刻での条件付き値）
   - baselineと比べた回復・悪化frame、欠測の長さ（最長・p95）、区間境界の指標、新たな12m/s棄却数
   - 回転の変動量。正解がないので「誤差」と呼ばない。
   - fitに使っていないカメラへの再投影。Issueの注意どおり、独立性の限界を併記する。
   - 数値計算の費用：CPU時間、p50/p95、peak memory、収束率、nfev/njev
7. **比較動画**：代表候補について、4視点＋3D skeleton＋meshの同期動画を作り、source・補正yaw・最終回転の時系列を併記する。
   - 誤反転らしい候補と、速い旋回・スイングらしい候補の両方を含める。
   - 描画は `knowledge/runs/run-meiji-multiview-scene/render_bodies.py` などの既存部品を再利用する。
   - Issueの短報に添えられる数本のH.264にする。
8. **clipのmanifestとsplit**：既存の47/11/11分割（上記）から、結果を見る前にvalidation・testの代表clipを固定する。Issueが挙げる現象（問題区間・正常区間・真の急旋回・サーブ/ストローク・遮蔽/復帰）を含むように選ぶ。
   - clip_016・clip_064は診断用として扱う。
   - 独立したrecordingが足りなければ、その限界を明記する。
   - 配置のreplayは安いので、coverage系の指標は69本全体でも測る。
9. **費用の実測と見積り**：1 clipで実時間とmemoryを測り、Issueの全条件の費用を見積もる。

## このターンで行わないこと（solver担当が並行で行う）

- temporal.py・mesh_placement.py・pipeline.yamlのplacement設定の変更。具体的には、向きの時間項の分離・明示off・最終回転項、solver方式S1–S3、失敗時の数値診断。
- このターンでsolverの目的関数を変えない。

## 成果とPR

- replay・trace・評価部品の実装PRを、**早めにdraftでpush**する。solver担当と#2743が使う予定。PR番号を最終報告に書く。
- 診断結果の記録は、knowledge記録専用PRとして実装PRとは分ける。

## 最終報告に書くこと

- 段階診断の結論：代表的な誤反転候補と真の旋回候補で、向きが初めて不安定になる段階。
- 最優先の原因仮説が支持されるか（補正yawだけを平滑化し、合成後のR_finalを正則化していない）。
- 欠測の再集計と、ユーザー診断との一致・不一致。
- 動画のパス、manifest、split。
- 全条件の費用見積り。
- S/B/Rの比較に向けた提案と、F/O/I/Kの必要性についての予備的な所見。
