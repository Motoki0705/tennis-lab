# #2710 共通基盤（foundation）：B00 2,048視点・共通manifest・A0・評価集合・下流学習の速度確認

担当Issueは #2710（standalone、Issue本文と受入条件が仕様の正本）。親の合意：本番GPU実験の直前まで準備を進める。軽いGPU使用だけを今から行い、本番（全件生成・下流学習・評価）は親が投入する。
並行して別ワーカーが天候2手法（W1/W2）と太陽光2手法（S1/S2）の公式コードを調査している。4手法の公式コードはライセンス確認待ちのため、このターンでは取得・ビルド・実行しない（あなたの範囲は手法に依存しない共通部分だけ）。

## このターンでやること

1. **B00 2,048視点の凍結**：既存の描画プールを再利用できるか先に確認する。候補は E: の `[local path]`（knowledge/nodes/synthetic_data_generation/000028）、現行のcourt scale公開物（dataset-version）、その他。必要条件：B00のtrain用2,048枚、現行v3教師（KP14・SEG・LINE・semantic LINE・pose）、各sampleのカメラK・姿勢・画像サイズ・trajectory ID・target courtが取得でき、他の生成器で同じ視点を描き直せること。足りなければ既存generatorで追加描画する（軽いGPU、下記の規模制限）。視点一覧は全条件の生成を始める前に凍結し、ハッシュを残す。
2. **学習と分離した少数視点の固定**：生成・校正・QA用の32視点、合成ストレス評価用の少数視点を、学習視点とtrajectory単位で分けて選ぶ。同じ元画像のvariantがtrainと評価に分かれないようにする。
3. **共通manifest**：Issue「1. 同じ元サンプルを5条件へ対応付ける」「2. 軸ごとの編集分布を揃える」の全項目を持つmanifest（schema・version・ハッシュ）を作る。編集対象1,024 IDの選択（seed固定、trajectory等の偏りを確認）、W1/W2の雨512・霧512と弱/中の同数割当、天候時刻・粒子seed（同時刻の別視点は同じ天候状態）、S1/S2の太陽方位0/90/180/270°・高度15/45/75°・直射光強度0.75/1.0/1.25の均等割当（1,024が36で割り切れない扱いを明示）、元scene/checkpoint・SfM・alignment・target court・撮影フレームの版とハッシュを含める。手法固有の値（粒子数・HDRファイルなど）は後で埋める欄として、未定であることを明示する。
4. **5条件の学習データの公開方法**：`train_data_scaling`（src/tasks/court_detection/scaling/README.md、configs/train_data_scaling.yaml）が読める形で、A0と、同じ1,024 IDの画像だけを差し替えたW1/W2/S1/S2の各2,048枚を公開する方法を設計・実装する。ラベル・ID・順序は全条件で同一、非編集の1,024枚はA0とバイト一致、編集画像だけが異なることを機械検証する。既存のdataset-version検証（request/plan/recipe照合）と衝突する場合は、静かに回避せず、最小の明示的な契約（例：外観差し替えvariant）を提案する。一度限りの実験進行用コードは knowledge/runs/ 配下に置き（共有memoryのユーザー判断）、srcの契約変更が必要な場合だけsrcを変え、テストを付ける。A0は実際に公開して検証する。W/Sは空の差し替えを使った検証（例：A0画像で差し替えた場合に完全一致）までで良い。
5. **実画像評価**：既存のvideo-disjoint registry（`real-video-v1` s42 など）を特定し、元store・hashを検証する。B00の元動画（`data/synthetic_data_generation/raw/tennis_court.mp4`由来）がTCD実評価に混入しないことを確認する。通常・強い影・逆光・雨・霧・unknownの層別タグを事前に付ける方法（対象split、件数、手順、所要、判定基準）を提案する。タグ付け自体はこのターンでは不要。
6. **下流学習の速度確認（軽いGPU）**：`train_data_scaling` preset（凍結DINOv3 ViT-B/16、幅768・8層、DPT512、batch 8 synthetic / 0 real、長辺512）でA0を100更新程度学習し、s/update、ピークVRAM、checkpoint・評価の所要（実画像val/test全件を1回評価する時間の見積もり）を測る。速度確認runは主比較に混ぜない。測定から、5条件×（学習＋評価）が下流6 GPU時間に収まる共通更新数Uの候補（1,000〜5,000の範囲）と、validation/checkpoint間隔・warmupの案を出す。Uは親が固定する。

## GPU・資源の規則

- GPUは必ず共有training queue（メインrepoの `.training_queue/`、`.agents/skills/training-queue/SKILL.md`）経由。worktreeから `TRAINING_QUEUE_DIR=[local path]` を明示して `add` する。queue workerは起動しない（親が稼働を確認済み）。
- 1jobは目安20分以内（他の親3者とGPUを共有している）。`--resource` は実測VRAMに合わせる。投入時は `--provider codex --session <あなたのsession> --issue 2710` と、再試行用に `--idempotency-key` を付ける。
- これ以上の規模（2,048枚を超える描画、本番の学習・評価）は投入せず、必要量の見積もりとコマンドを報告する。
- 出力はworktreeの `outputs/`（E: の .worktree-outputs）か、データは `data/` の新しいversionディレクトリに置く。既存の公開物・storeを上書きしない。

## 進め方と報告

- 外部の結果（queue job、長時間ローカルコマンド）を待つ場合は共通指示の形式で宣言して終了し、結果を受け取ったターンで続ける。
- コードを変えたら意味のあるテストとpre-commitを通し、ready PRを作る（PR本文は日本語、`Refs #2710`。Closesは書かない）。
- 最終報告に含めるもの：凍結した視点・manifestのパスとSHA-256、既存プール再利用の可否と根拠、A0公開物の検証結果、5条件公開方法の設計と残作業、実画像registryの特定結果・B00混入の確認・層別タグの提案、速度・VRAM実測とU候補の計算、PR番号と完全HEAD、未確認事項、親の判断が必要な点。
