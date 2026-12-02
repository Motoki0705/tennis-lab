# #2702 担当「dinov3」: DINOv3 ViT-7B/16＋公式Plain-DETR head の資産固定・adapter実装・実行可能性の見積もり

担当Issueは #2702（standalone、本文と完了条件が仕様の正本）。この担当は DINOv3 ViT-7B/16 + 公式 COCO2017 detection head（torch.hub の `dinov3_vit7b16_de`）だけを扱う。Co-DINO 2重みは別担当「codino」が並行して扱うので、そのファイルには触れない。

## このターンの範囲

人間の指示: 本番のGPU実験の直前まで、実装・テスト・資産確認・CPU検証・GPU所要見積もりを進める。軽いGPU使用（smoke、少数画像での動作・VRAM確認）は今から可。本番の全件計測はこのターンでは投入しない。

**重みはまだ手元に無い。** 公式hubは backbone `dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth` と head `dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth` を要求し、どちらも DINOv3 License の申請フォームで届く署名付きURLだけで配布される（手元の `ckpt/dinov3/` には ViT-S/S+[local path] のみ）。親が人間に入手を依頼中。署名なしURLへのアクセスや別配布物の流用など、認証・許諾の回避はしない。分類用backbone単体や非公式の別モデルを同一条件とみなさない（Issue本文）。

## 既存基盤（読み取り専用）

- 比較の契約・既存結果: `knowledge/runs/run-meiji-player-model-comparison/README.md`。雛形は RT-DETRv4（`rtdetrv4.md`・`rtdetrv4.py`）。精度は `prediction_rows.py`（schema `player_model_predictions_v1`）と `src/tennis_scene/evaluation/player_pose/`、速度は #2496 の `knowledge/runs/run-person-model-speed-baseline/run.py` と `src/utils/inference_benchmark.py`、TRTは `src/utils/models/tensorrt_*`。
- 評価bundle `meiji_4cam/multiview-player-evaluation-v1`（manifest SHA-256 `3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580`）、速度入力 `meiji_4cam/person-model-speed-v1`（SHA-256 `64c74d75e5f1afe869911f1620b9c8e8a793fc4c4e4ac830f4abd97b21fb1a62`）。元フレームは1920×1080。
- 既存ファイル・保存予測・採点器は変更しない（#2707 の親と合意済み）。

## 置き場所（#2707 と合意済み）

- 新しいrun `knowledge/runs/run-meiji-codetr-dinov3-detection/` のうち、この担当のファイルは `dinov3_detr.py`（adapter・CLI）と `DINOV3.md`（資産・推論契約・見積もり・smoke結果）、および必要なら `dinov3_*.py` の補助scriptだけ。run直下の `README.md` と `codino*`・`CODINO.md` は別担当のファイルなので作らない・編集しない（最終統合は親が行う）。
- adapterは `rtdetrv4.py` と同じ呼び出し口にする: `Assets(...).verify()`、`load_detector(assets, backend, device, engine_dir)` がBGR uint8画像列から `list[Predictions]`（元画像pixelの xyxy・person score）を返す、`benchmark_adapter(...)`、`accuracy`[local path]`speed`（必要なら `export`[local path]`build`）のサブコマンド。#2707 が将来importする可能性があるので、import時に副作用を起こさない。
- 単発実験のコードは常設srcに置かない。テストは `tests/unit/knowledge/` の流儀で、CPU・重み不要のfixtureで契約を検査する。

## 必要な調査と固定

1. 公式コード（facebookresearch/dinov3）を特定のcommitに固定する（ローカルに版の違うcheckoutが複数あるので、どれも黙って使わず、固定したcommitをworktree内の資産dirへcloneする）。DINOv3 License の条文を読み、評価利用・本番利用・再配布の可否を別々に記録する。
2. 公式の検出評価の推論契約: 入力前処理（短辺2048の規則、最大長、正規化、RGB）、`n_windows_sqrt=3` の窓分割の意味と計算量、`num_queries_one2one`[local path]`topk=1500`[local path]`reparam` の後処理、COCO 91-id での person の扱い、公式評価で使う dtype（bf16 autocast 等か）、TTAなしの通常推論。hubの `load_state_dict(..., strict=False)` に対し、adapterでは missing/unexpected key を明示的に検査して想定外があれば失敗させる（黙ったfallback禁止）。
3. モデル全体と部位別のパラメータ数（meta deviceで実体化せず数える）、重みファイルのdtype・期待バイト数。
4. FP16（Issue主条件のPT16/TRT16）で7Bが数値的に成立するかの論点（公式がbf16前提なら、FP16のoverflow/NaNリスク）を整理する。BF16などの別条件は提案に留め、勝手に主条件を置き換えない。

## 実装と検証

- `accuracy`（PT16、batch 1、6,844画像全件、`accuracy.json` に条件・重みhash・upstream commit・runtime・予測hash・採点を記録）、`speed`（#2496の固定96画像・順序、30 warm-up・300反復、PyTorch 4/OpenCV 1 threads）を RT-DETRv4 と同じ契約で実装する。PT32全件はスコープ外（`PT32計測はスコープ外（ユーザー判断 2026-11-25）`）。
- 重みの読込は、27GB級のFP32 checkpointをhost RAM（WSL2で約39GB、他プロセスと共有）に丸ごと展開しない方式（mmap読込とtensorごとのGPU転送・dtype変換など）にする。WSL2がRAM上限で落ちた事例が共有memoryにある。
- CPUテスト: 公式 `build_model` を小さなbackbone設定・乱数重みで組み、前処理の逆変換（元画像pixelへの座標復元）、person classの抽出、空検出、非有限値の拒否、batch内の順序、checkpoint key検査の失敗系を検査する。
- 見積もり: 公式設定（短辺2048、1920×1080入力）での1画像あたりFLOPs、PT16のピークVRAM（重み＋head＋活性化＋CUDA context）、6,844画像全件と速度計測（96画像×330反復×batch 1/2）のGPU時間、ディスク、ONNX/TRT変換の可否（2GB超のexternal data、16GB GPUでのbuilder所要）を表にする。
- 軽いGPU probe（このターンで可、任意）: 公式重みが無くてもVRAMと時間は測れるので、公式構成の7B＋headを meta device から GPU 上に直接FP16で実体化（乱数・ゼロ初期化、host RAMにFP32で載せない）し、公式解像度の1〜2画像でforwardしてピークVRAMとforward時間を測ってよい。条件: 共有queue（メインrepoの `.training_queue/`、`TRAINING_QUEUE_DIR` をメインrepo rootの `.training_queue` に明示）へ `--resource all`、`--provider codex`、`--issue 2702` で投入し、`torch.cuda.set_per_process_memory_fraction` 等で上限を14GiBに抑える（16GB GPUのVRAM上限付近でWindowsホストが固まった事例があるため）。全体10分以内。OOMになったら上限を上げて再試行せず、その事実を記録して親へ返す。乱数重みの結果は精度・数値安定性の根拠にしない。queue workerは起動しない（親が稼働を確認済み）。結果を待つ必要があれば `wait.kind: "queue"` で宣言して終了し、結果を受けたターンで続ける。
- 16GBで公式条件が安全に収まらない場合、解像度縮小・CPU offload・量子化・クラウドなどは同一条件の代替にせず、所要と影響を添えた別条件の提案として親へ返す（量子化・クラウドは対象外で人間判断）。

## 成果の返し方

- 専用worktreeでcommitし、ready PRを作る（PR本文は日本語、`Refs #2702`。closingは書かない）。pre-commit・関連テスト・`scripts.ci_metrics.prepush` を通す。
- 最終報告に: 固定した資産表（commit・ファイル名・期待SHA-256/バイト数・params・license区分）、推論契約、重み到着後に親が行う確認手順（SHA-256固定、CPU/GPU smoke のコマンド）、VRAM・時間・ディスクの見積もり表（probe実測があればその数値）、主条件PT16/TRT16の実行可否の見通しと根拠、人間判断が必要な事項と選択肢。
