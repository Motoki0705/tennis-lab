# #2707 primary: assets の統合、逐次runner、速度の差の切り分け

評価基盤と単フレーム対照の時間診断・速度計測をありがとう。次の作業を頼む。

## 1. assets の統合

補助担当 `assets` が `origin/codex/parent-2707-issue-2707-assets` の `8318f9afcef1c714f3b5447463338887ad50a505` に、`sequence_contract.py`・`taq_motr.py`・`memotr.py`・`msda.py`・`setup_env.sh`・`ASSETS.md`・`TRT16.md`・ONNX export とテストを push した。これをあなたの branch に merge し、競合を解消して統合HEADでテストを通す。assets の adapter は CPU FP32 で公式推論と完全一致、ONNX Runtime CPU とも parity 済み（receipt は assets の worktree の `outputs/asset-audit/`）。

## 2. 逐次 runner と採点

- `SequentialDetector` を `SeriesLedger` に接続し、24系列を各 `SeriesKey` で reset して表示順に入力する runner を作る。stride 1（13,656入力）と stride 2（6,844入力）を入力列の生成で切り替え、receipt に記録する。
- 出力を「native検出出力」（lifecycle 前の全有効query、`player_model_predictions_v1`）と「native track 出力」（公式閾値・lifecycle 後、ID付き sidecar）の2条件に分けて保存し、それぞれを既存の採点器と時間診断で採点する。検出queryだけの出力は診断として別に集計する。モデル別の公式閾値と共通 score ≥ 0.50 を併記する。
- track 出力の ID 診断（ID switch・断片化・ID一貫性。対応を確認できた点・遷移だけを分母にする）と、`origin` が当該フレームの decoder 出力でない行を観測ありと数えない集計を実装する。
- 条件の一覧を固定する（判断ID `aa8495b8126e4078b60a5069fc4c1513`）。PT16: TAQ 標準 stride 1・stride 2・`qpn_interact_max_state=-1`、MeMOTR 標準 stride 1・stride 2・`long_memory_lambda=0`・`0.04`。TRT16: 両モデルの標準 stride 1（assets の engine 構築と parity が通った場合）。
- 時系列モデルの速度は、単フレーム対照と同じ速度manifest（3区間×(30 warm-up＋100定常)、長系列 `028/cam3` 1,288フレーム）で、初期化、最初の出力までの遅延、定常 ms/frame、クリップ全体時間、長系列のメモリ増加を分けて測る。host側の ID 管理・lifecycle も計測区間に含める。
- 全件の精度ジョブと速度ジョブを、training queue に投入できるスクリプト（条件ごとに1 job、または1 job で順に実行して途中から再開できる形）として用意する。**このターンでは投入しない。** 実重みの GPU 実行は人間の回答待ち（親が回答を受けて投入を指示する）。
- CPU テストは偽の `SequentialDetector` で行う（2系列の reset 分離、stride 2 の入力列が採点点列と一致すること、raw と track の保存と再読込、`origin` の扱い、ID 診断の手計算 fixture）。**このターンで実重みを新たに動かさない。**

## 3. 単フレーム対照の速度が既存値より遅い理由の切り分け

連続区間の定常 P50 が既存の固定96画像の値より大きい（例: RF-DETR-L TRT16 54.78 ms 対 既存 26.43 ms、DINO TRT16 114.68 対 94.79）。P95 も大きく伸びている（RF-DETR-L TRT16 167.75 ms）。保存済みの生データ（各反復の stage wall と CUDA event の model 時間、時刻）から、差が GPU 側か CPU 側（前処理・後処理・同期・他プロセスとの CPU 競合）かを切り分ける。計測時に他の local job・pytest などが CPU を使っていたか、記録から分かる範囲で確認する。

時系列モデルとの比較を公平にするため、今後の速度計測では次を守る案を作って報告する。
- 単フレーム対照と時系列モデルを同じ job・同じ時間帯に続けて測る。
- 計測の前後で loadavg と CPU を使う他プロセスを記録する。
- 他の負荷がある条件の扱い（再計測か注記か）を事前に決めておく。

既存の96画像の表とは測定条件が違うので、比較はしない。

## 受け渡し

テストと pre-commit を通して commit・push する（PR はまだ作らない）。長い検証は local job で宣言してよい。返すもの: 統合HEAD、ファイル一覧、テスト結果、条件一覧と各 job の見積もり（GPU時間・VRAM・ディスク）、速度の差の切り分け結果と計測手順の案、未解決点。
