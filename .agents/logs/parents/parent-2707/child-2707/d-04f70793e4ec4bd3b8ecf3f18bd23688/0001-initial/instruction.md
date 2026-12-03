# #2707 primary（統合担当）: 連続入力の評価基盤の設計調査（planningターン）

Issue #2707 本文が仕様の正本。今回は調査と設計提案だけを返す（コード変更・commit・PRはまだ不要）。並行して補助担当 `assets` が4モデルの公開資産・依存・ライセンスを調べているので、モデル固有の資産調査はしない。

## 前提（親が確認済み）

- 既存の人物検出比較の基盤: 採点器 `src/tennis_scene/evaluation/player_pose/`（README・scoring.py・bundle.py）、評価bundle `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-player-evaluation-v1`（manifest SHA-256 `3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580`）、元媒体 `.../benchmarks/multiview-v1`、既存run `knowledge/runs/run-meiji-player-model-comparison/`（README・`prediction_rows.py`・`compare_conditions.py`・`comparison-evidence.json`・`conditions.csv`・`rtdetrv4.py` などのadapter）、速度harness `knowledge/runs/run-person-model-speed-baseline/`（#2496/#2497、timing-protocol.json）。
- #2702 の親（Farah）と合意済み: 採点器・#2495 bundle・既存runの既存ファイルと保存予測は読み取り専用。#2707 の実験コードと記録は `knowledge/runs/run-meiji-temporal-detr-detection/` に置く。予測は `player_model_predictions_v1`（6,844画像のfull cohort）に合わせる。#2702 の adapter は `rtdetrv4.py` と同じ形（`Assets(...).verify()` → `load_detector(...)` が BGR 画像列から `list[Predictions]` を返し、`benchmark_adapter(...)` を持つ）で `knowledge/runs/run-meiji-codetr-dinov3-detection/` に置かれる予定。
- 共有memoryの判断: 一度限りの実験進行用コードは常設のsrcから除き、再現scriptと実行記録をknowledgeに残す。ただし再利用が見込める部品は src/utils 等へ切り出す（AGENTS.md）。

## 調べて提案すること

1. **連続入力の範囲**: 評価cohort（6clip×4cam、1,711元frame、6,844画像）の採点frameが各clip内でどれだけ連続しているか（frame番号の区間・欠け）を実データで数える。各clip・cameraについて、時系列モデルへ与える連続区間（採点区間＋前置きwarm-up）の候補と総frame数を出す。元動画のfps・解像度・コーデック・hashと、frame番号の対応を既存のmedia pinで照合する方法を示す。
2. **時系列入力契約**: clip/camera単位の状態初期化、時刻順の逐次入力、因果性（過去のみ／未来frame使用）・lookahead・warm-up・clip境界padding・入力fps/strideを記録するreceiptの形、採点frameの出力抽出と `player_model_predictions_v1` への整形、native decoderの検出出力とMOTの最終track出力（ID付き）を別ファイル・別条件として扱う形。予測・補間BBoxや遮蔽中のtrack保持を観測ありと混同しないための記録項目。
3. **時間方向の診断指標**: Issue本文「A. 時系列品質」の各指標（欠測runの長さ frames/秒の中央値・P95・最大、再出現から再検出までの遅延、交差時の独立box維持、重複・統合box、BBox位置・サイズの時間的残差）を、既存の部分参照（選手のみ、quality mask、参照欠測は不明扱い）の上でどう定義するか。分母・不明区間の扱い・元動画の動きをjitterと誤認しない方法を具体化する。単フレーム対照（既存DINO・RF-DETR-L・ECDet・RT-DETRv4の保存予測）にもそのまま適用できるか（保存予測は採点frameのみ。採点frameが連続なら適用可能か）を確認する。
4. **難例の層別**: 小人物・近接/遮蔽・画像端・動きの大きさ別・camera/clip/選手別を、既存の定義と分母に合わせて再利用できるか。既存の採点器にない層（動きの大きさ・交差）は新たに定義が要るので、参照データから決定的に計算する定義案を出す。
5. **連続区間の速度manifest**: 既存の固定96画像（ランダム/疎）とは別に、全モデル共通の連続区間・前置きwarm-up・繰返し単位（リセットを挟む系列長）・30 warm-up/300反復相当のサンプル数を定義する案。初期化・最初の出力までの遅延・定常ms/frame・クリップ全体時間・長系列でのメモリ増加を分けて測る計測項目。#2497 harness の同期境界・NVML/torch peakの記録をどう再利用するか。単フレーム対照（DINO・RF-DETR-L・ECDet-L/X O365・RT-DETRv4、可能なら #2702 の Co-DETR）を同じ連続入力で再計測するのに必要な既存adapterの呼び出し口と所要時間の見積もり。
6. **コードの置き場所と分割**: 上記のうち、knowledge run に置く単発コードと、src 側へ切り出すべき再利用部品（例: 時間方向の検出指標）を区別した提案。既存の採点器・既存runの既存ファイルを変更せずに済むか。テスト設計（tests/README.md のテスト作成方針に従う。CPU fixture で守る契約と検出したい不具合）。
7. **GPU所要の見積もり**: 単フレーム対照の連続区間再計測に要する GPU 時間・VRAM・ディスク（既存の速度・VRAM記録から算出）。時系列モデル側の見積もりは assets 担当の結果と合わせて親が統合するので、frame数など共通の数字を出す。

## 制約

- GPUは使わない（このターンはCPUでの調査のみ）。共有 training queue に投入しない。
- 既存runの既存ファイル、採点器、評価bundle、既定recipeを変更しない。3cam・疑似GTの変更は対象外。
- 不明点・Issue本文と実データの食い違いは推測で埋めず、影響と選択肢を添えて報告する。

## 返すもの

上記1〜7の結果（実データで数えた数値は根拠のコマンド・ファイルを添える）、実装計画（ファイル構成・関数の境界・テスト）、未解決点と親・人間の判断が必要な事項。最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。
