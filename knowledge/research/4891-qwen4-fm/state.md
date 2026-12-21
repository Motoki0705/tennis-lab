# 研究の現在地

- [研究 Issue #4891](https://github.com/Motoki0705/tennis-lab/issues/4891) 本文の固定条件 v1 が正本。2026-12-21 本人合意。
- 実装は次まで commit 済み。作業場所は `issue-4891-qwen4-fm`、記録ブランチは `research/4891-qwen4-fm`、統合 draft PR は [#4893](https://github.com/Motoki0705/tennis-lab/pull/4893)。
  - A1: 入力表・教師
  - A2: トスのリリースの AI 提案
  - A3: 本人レビューの変換
  - B: 凍結 Qwen4 の特徴抽出
  - C: FM の学習・生成・評価・再生
- 教師は `match001-v1/teacher`（status reviewed、リリースは `match001-releases-v1`、75 区間）。
  - 本人のレビューは 2026-12-21 に完了: human_reviewed 68、human_annotated 7。
  - クリップ開始前のリリースは T007・T034。
  - フォールトした 1 本目のサーブのボールも教師に含めると本人が確認した。
- [E001](experiments/E001.md) の S1 の不一致は解釈 A（BF16 の丸めの差が深い層で増幅）と判定し、分割 prefill（chunk 1024）を採用した。
  - S2 を通過し、全 220 例の特徴 `m001-qwen4-v1` を抽出済み（LSF 4676、commit `50f153a`）。Drive の控えは完了確認待ち（CPU ジョブ 4678）。
- [E002](experiments/E002.md) は FM の smoke（S3・S4）を通過し、本番学習を実行中（LSF 4683、run `20261221T195241Z-91fa`）。終了見込みは 12/22 13 時ごろ JST。
  - [本番設定](../../../src/tasks/mono_scene_fm/configs/fm_d384_l6.json) は D=384・6 heads・6 層、32 万更新（commit `3e74eb332`）。
- 現在の best は未測定。[H001・H002](hypotheses.md) とも未検証。
- GPU 占有は学習開始前まで約 5.07 時間、本番学習を含めて約 12.27/40 時間の見込み（meiji-ia A100 80GB 1枚、並列1本、2027-01-04 まで）。トスの AI 提案は 75 件で約 11.9 万トークン。
- サーバーの配置（`/hpc_share/$USER/` 起点）:
  - 環境は `qwen4-4891/`
  - 入力は `data/4891-match001-v1/`
  - 教師は `data/mono_scene_fm/match001-v1/teacher/`
  - 特徴はローカル XFS の `/var/tmp/$USER/mono_scene_fm_features/<版>/`
- 次は評価と動画。夜間の自動進行は本人承認済み。12/22 05:00 ごろ JST に VPN が切れ、本人の認証待ち。評価ジョブの投入には再接続が必要。

## 最終testの事前登録

固定条件 v1 では最終 test を開かない。[E002 の事前登録](experiments/E002.md#事前登録した評価)に従い、最終 step（32 万）の EMA・seed 0 を同一試合の val 44 例で評価する。
