# #2702 担当「codino」: Co-DETR（Co-DINO）2重みの資産固定・adapter実装・CPU検証・軽いGPU smoke

担当Issueは #2702（standalone、本文と完了条件が仕様の正本）。この担当はCo-DINOの2重みだけを扱う。DINOv3 ViT-7B/16＋Plain-DETRは別担当「dinov3」が並行して扱うので、そのファイルには触れない。

## このターンの範囲

人間の指示: 本番のGPU実験（6,844画像の全件精度・96画像の速度計測・TRT全件など）の直前まで、実装・テスト・資産確認・CPU検証・GPU所要見積もりを進める。軽いGPU使用（smoke、少数画像での動作・VRAM確認）は今から可。本番の全件計測は、親がGPUの空きを確認してから次のターンで指示する。このターンでは全件計測をqueueに投入しない。

対象（Issue本文の表）:
- Co-DINO Swin-L、Objects365事前学習→COCO（公開COCO box AP 64.1）
- Co-DINO ViT-L、Objects365事前学習→COCO（65.9はTTAあり。主比較はTTAなし）

## 既存基盤（読み取り専用）

- 比較の契約・既存結果: `knowledge/runs/run-meiji-player-model-comparison/README.md`。最も近い雛形は RT-DETRv4（`rtdetrv4.md`・`rtdetrv4.py`・`rtdetrv4_run.sh`）。精度は `prediction_rows.py`（schema `player_model_predictions_v1`）と `src/tennis_scene/evaluation/player_pose/`（`load_manifest`・`load_reference_frames`・`score_players`）、速度は #2496 の `knowledge/runs/run-person-model-speed-baseline/run.py`（固定96画像・順序・timing protocol）と `src/utils/inference_benchmark.py`、TRTは `src/utils/models/tensorrt_*`。
- 評価bundle: `meiji_4cam/multiview-player-evaluation-v1`（manifest SHA-256 `3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580`）。速度入力 `meiji_4cam/person-model-speed-v1`（SHA-256 `64c74d75e5f1afe869911f1620b9c8e8a793fc4c4e4ac830f4abd97b21fb1a62`）。
- 上記の既存ファイル・保存予測・採点器は変更しない（#2707 の親と合意済み）。変更が必要と判断したら、編集せずに理由を親へ返す。

## 置き場所（#2707 と合意済み）

- 実験コードと記録は新しいrun `knowledge/runs/run-meiji-codetr-dinov3-detection/` に置く。この担当のファイルは `codino.py`（adapter・CLI）、`codino_run.sh`（全件計測をまとめるqueue用script、必要なら）、`CODINO.md`（資産・推論契約・見積もり・smoke結果）、run直下の `README.md`（run全体の目次。DINOv3節は「別担当が追加」とだけ書いて空けておく）。`dinov3*`・`DINOV3.md` は別担当のファイルなので作らない。
- adapterは `rtdetrv4.py` と同じ呼び出し口にする: `Assets(...).verify()`、`load_detector(assets, backend, device, engine_dir)` がBGR uint8画像列から `list[Predictions]`（元画像pixelの xyxy・person score）を返す、`benchmark_adapter(...)`、`accuracy`[local path]`speed`[local path]`export`[local path]`build` のサブコマンド。#2707 が連続区間の速度計測でこのadapterをimportする予定なので、import時に副作用（sys.path汚染の残留・GPU確保など）を起こさない。
- 単発実験のコードは常設srcに置かない。テストは既存の `tests/unit/knowledge/` の流儀で、CPU・重み不要のfixtureで契約を検査する。

## 必要な調査と固定

1. 公式ソース（Sense-X/Co-DETR と、mmdetection 3.x の `projects/CO-DETR` のどちらが各重みの公式配布元か）、checkpoint名・URL・バイト数・SHA-256、config、学習データ、モデル全体のパラメータ数、コード・重みのライセンス。評価利用・本番利用・再配布の許可を別々に記録する。認証や許諾の回避はしない。公開重みが無い、またはライセンスが評価利用を許さない場合は実装を止めて親へ返す（人間判断事項）。
2. 公式のtest pipeline（resize規則・keep_ratio・pad divisor・正規化・RGB/BGR）、query数、query headの後処理（top-k、soft-NMS等の有無とパラメータ）、person class mapping、TTAなしの通常推論。補助head（ATSS・Faster R-CNN系）が推論に使われるかを公式configで確認する。
3. 依存関係: 共有 `.venv`（torch 2.13.0+cu130、RTX 5060 Ti sm_120、mmcv/mmdet未導入）を変更しない。必要な追加パッケージはRT-DETRv4と同様に別targetへ入れて `PYTHONPATH` で足す。mmcv の CUDA ops が必要な場合、ビルド可否・代替（repo既存のDINO用 MultiScaleDeformableAttention 拡張、PyTorch実装など）を比較し、選んだ実装を明示的に指定する。黙ったfallbackは禁止。代替演算を使うなら、公式実装との数値照合（同一入力で box・score の差）を少数フレームで記録する。
4. スコア閾値は評価データを見る前に事前固定する。既存adapterと同様、公式後処理のperson行とscoreを保持し、共通0.50のRecallは採点器側で出す。

## 実装と検証

- `accuracy`（PT16/TRT16、batch 1、6,844画像全件、`accuracy.json` に条件・重みhash・upstream commit・runtime・予測hash・採点を記録）、`speed`（#2496の固定96画像・順序、30 warm-up・300反復、PyTorch 4/OpenCV 1 threads、batch 1と2を別プロセス）、`export`（ONNX、CPU）、`build`（TRT FP16、queue）を RT-DETRv4 と同じ契約で実装する。PT32全件はスコープ外（2026-11-25のユーザー判断。`PT32計測はスコープ外（ユーザー判断 2026-11-25）`）。変換診断に必要な限定的なFP32対照だけは可。
- TRT: ONNX化の可否（deformable attention、soft-NMS等）を先にCPUで検証する。未対応なら理由を記録し、別backendへの暗黙fallbackはしない。
- CPUテスト: BBox契約（元画像pixelへの座標復元、resize/padの逆変換）、person classの抽出、空検出、非有限値の拒否、batch内の順序、2人の区別できる人物と空画像。
- CPU smoke: 公式重みで実フレーム（RT-DETRv4と同じ `video_000/clip_003`、`cam0`、source frame 120 など）を推論し、人物検出数とscoreを記録する。
- 軽いGPU smoke（このターンで可）: 共有queue（メインrepoの `.training_queue/`、`TRAINING_QUEUE_DIR` をメインrepo rootの `.training_queue` に明示）へ `--resource all`、`--provider codex`、`--issue 2702` で、数枚〜十数枚の画像だけのPT16 smokeを投入する（各重み数分以内）。ピークVRAM（torch peak・NVML）、1画像あたりの時間、出力の健全性を記録する。queue workerは起動しない（親が稼働を確認済み）。smokeの結果を待つ必要があれば `wait.kind: "queue"` で宣言して終了し、結果を受けたターンで続ける。
- GPU所要の見積もり: 各重み×PT16/TRT16の全件精度・速度・TRT build の時間、ピークVRAM、ディスク（重み・ONNX・plan・予測）を、smoke実測に基づいて表にする。16GB GPUのVRAM上限付近でWindowsホストが固まった事例があるので、ピークに余裕（目安 14GiB 以下）が無い条件は本番に進めず親へ返す。OOMや上限超過の場合に解像度を下げるなどの変更は同一条件の代替にせず、別条件として提案に留める。

## 成果の返し方

- 専用worktreeでcommitし、ready PRを作る（PR本文は日本語、`Refs #2702`。closingは書かない）。pre-commit・関連テスト・`scripts.ci_metrics.prepush` を通す。
- 最終報告に: 固定した資産表（URL・SHA-256・bytes・params・license区分）、推論契約、依存の導入方法、CPU/GPU smokeの数値、全件実行の見積もり表（GPU時間・VRAM・ディスク）、本番投入用のqueueコマンド（全件精度・TRT export/build・速度を含む）、未解決点と人間判断が必要な事項。
