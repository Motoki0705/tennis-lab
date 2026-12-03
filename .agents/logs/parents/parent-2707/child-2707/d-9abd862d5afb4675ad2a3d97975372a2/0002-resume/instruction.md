# #2707 assets: TAQ-MOTR Mix・MeMOTR の逐次推論adapter（PT16）を実装する

前回の調査ありがとう。親の判断（判断ID `5f3d845b62f4462cbda7d1cee9764733`）と、このターンの範囲を伝える。

## 親が決めたこと

- 実行対象は TAQ-MOTR Mix と MeMOTR の2系列。ARUDet・MotionDETR は人間に扱いを質問中で、このターンでは触らない。
- **重みの利用条件は人間に質問中**（掲示板）。回答が来るまで、実重みは CPU での読込と少数フレームの照合（adapter が上流の公式推論と同じ出力を返すことの確認）に限る。GPU と training queue は使わない。
- TAQ-MOTR Mix は固定commitに同梱の `configs/sportsmot_train.yaml`（重みと strict 一致）で測る。Mix専用の設定は公開されていないことを記録する。
- 主条件は全元フレーム入力の stride 1（59.94fps）。副条件として stride 2（29.97fps、採点フレームと一致）を PT16 で測る。adapter は stride を持たず、与えられたフレームを順に処理する（stride は呼び出し側の入力列で決める）。track寿命などフレーム数で決まる設定は、設定値と入力fpsでの秒換算の両方を `describe()` に出す。
- 「native検出出力」は、track の採否・ID閾値・補間より前の decoder 出力の全有効query（検出queryと追跡queryの両方）の人物scoreとBBoxとする。検出queryだけの出力は診断用に query種別で区別できればよい。最終track出力（ID付き、公式の閾値と lifecycle 適用後）は別に返す。

## ファイルの分担（primary と並行作業。衝突させない）

`knowledge/runs/run-meiji-temporal-detr-detection/` のうち、このターンでは次だけを作る。`README.md`、媒体計画、系列runner、採点・速度・集計、`src/` 側の時間指標は primary が作るので触らない。

- `sequence_contract.py` — 逐次検出器のメモリ上の契約（あなたが所有する。primary はこれを import して runner を書く）
- `taq_motr.py`、`memotr.py` — 各adapter
- `msda.py`（または同等）— 検証済み DINO MSDA 拡張の明示ロードと FP32 境界
- `setup_env.sh`（または同等）— 共有 `.venv` を汚さない専用環境の構築手順（出力先は repo 外か `.worktree-outputs/` 配下）
- `ASSETS.md` — 2系列の資産・利用条件・学習データ・時系列構造・出力口・設定の固定値（前回の調査結果を記録として残す。ARUDet・MotionDETR の入手不可の根拠もここに残す）
- 上記のテスト（run同梱の test か `tests/` 配下。既存の run の慣習に合わせる）

### `sequence_contract.py` に置く契約（この形を守る。変える必要があれば理由を報告）

- `SeriesKey(clip_id: str, camera_id: str)` — `FrameKey` と同じ表記の clip_id・camera_id。
- `RawRows` — `boxes_xyxy (N,4) float32`（元画像pixel）、`scores (N,) float32`（人物の確率 0〜1）、`query_kind (N,) uint8`（0=検出query、1=追跡query）。lifecycle・閾値前の全有効query。
- `TrackRows` — `boxes_xyxy (M,4)`、`scores (M,)`、`track_ids (M,) int64`（camera-local、系列ごとに reset）、`origin (M,) uint8`（0=当該フレームのdecoder出力に由来、1=当該フレームの根拠なしに保持・予測した行、2=不明）、`raw_index (M,) int64`（対応する `RawRows` の行、無ければ -1）。
- `StepOutput(source_frame: int, last_consumed_frame: int, raw: RawRows, tracks: TrackRows)` — 出力が指す元フレームと、出力時点で最後に読んだ元フレーム（未来参照の検査用）。
- `SequentialDetector`（Protocol）— 属性 `model_id`・`backend`・`lookahead_frames`、メソッド `reset(series: SeriesKey) -> None`、`step(frame_bgr: np.ndarray, source_frame: int) -> list[StepOutput]`、`flush() -> list[StepOutput]`、`describe() -> dict`（source commit、weight・config SHA-256、入力解像度、前処理、閾値、track寿命の値と秒換算、履歴設定、precision・MSDA境界、乱数・決定性の設定）。
- shape・dtype・有限値・座標の範囲・`raw_index` の範囲を検査する validator を契約側に置き、違反は例外にする（黙って直さない）。

## 実装すること

1. 両adapter: 上流の固定commitの公式推論と同じ前処理（TAQ: 短辺768・長辺上限1536・32の倍数、RGB[0,1]。MeMOTR: 短辺800・長辺上限1536、ImageNet正規化）、`reset` で track・memory・ID counter を初期化、`step` で decoder 出力を lifecycle 前に取得して `RawRows` に、公式 lifecycle 後の出力を `TrackRows` に変換する。元画像 xyxy への復元を確かめる。上流コードは固定commitの checkout を import し、repo に複製しない（必要な互換パッチは最小にして理由を記録する。TorchVision 0.28 の `RandomResize` 問題など）。
2. 時系列モジュールの感度（Issue の条件B）の設定を、adapter の明示引数として受けられるようにする。TAQ は `qpn_interact_max_state`（-1 で HQG への履歴入力なし）、MeMOTR は `LONG_MEMORY_LAMBDA`。標準値以外の条件の具体値は案として報告する（親が事前に固定する）。
3. PT16: CUDA の AMP（FP16）＋ MSDA の FP32 境界。このターンは GPU を使えないので、CPU で FP32 経路を検証し、PT16 の経路はコード上の境界とテスト（CUDA不在ならskipの理由を明示）にとどめる。
4. CPU テスト（実重み不要の偽ネットワーク）: 異なる2系列で reset が状態を分離する、lifecycle 前の行の取り出しと query種別、座標復元（非対称な画像サイズ）、空フレーム、`raw_index` の対応、`last_consumed_frame == source_frame`（lookahead 0）、validator が不正な shape・NaN を拒否する。tests/README.md のテスト作成方針に従い、守る契約と検出したい不具合をテスト名と docstring で示す。
5. 実重みの CPU 照合: Meiji の連続した数フレーム（例 `video_000/clip_003` cam0 の 0〜5）で、adapter の `TrackRows` が上流の公式推論入口（`script/inference.py`・`submit_engine.py` 相当）の出力と一致すること、同じ系列を reset 後に再実行して一致することを確認し、receipt（JSON、フレーム・SHA-256・差分）を作業出力に残す。
6. pre-commit（ruff・mypy）とテストを通して、`codex/parent-2707-issue-2707-assets` に commit・push する。**PR は作らない**（primary が統合する）。

## 返すもの

commit SHA（完全）と push 先、ファイル一覧、契約の最終形、テスト結果（件数・所要）、実重み CPU 照合の結果、PT16 の GPU smoke に必要なコマンド案と VRAM・時間の見積もり、TRT16 変換の着手計画、感度条件の具体値の案、未解決点。最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。
