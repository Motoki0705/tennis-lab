# 研究の現在地

- [研究 Issue #4891](https://github.com/Motoki0705/tennis-lab/issues/4891) の記録が正本。2026-12-22 の本人指示で固定条件 v2 の比較を事前登録した。進捗は [3D再構成の実験ボード](https://claude.ai/artifact/TpAHijmCKqwuMjYF3jAKtt) に示し、差があれば Issue の記録に合わせる。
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
  - S2 を通過し、全 220 例の特徴 `m001-qwen4-v1` を抽出済み（LSF 4676、commit `50f153a`）。Drive への控えも検証済み（CPU ジョブ 4678）。
- [E002](experiments/E002.md) は本人の指示で 152,321 更新で中止（LSF 4683、run `20261221T195241Z-91fa`、`cancelled`）。15 万更新の checkpoint の Drive 公開は未確認。
- 正式な best は未測定。[H001](hypotheses.md) は 14 万更新の EMA の下見で骨盤の動きと震えに課題が残った。H002・H003 は未検証。
- GPU 占有は約 8.2/40 時間、残り約 31.8 時間（meiji-ia A100 80 GB 1 枚、同時 1 ジョブ、2027-01-04 まで）。トスの AI 提案は 75 件で約 11.9 万トークン。
- サーバーの配置（`/hpc_share/$USER/` 起点）:
  - 環境は `qwen4-4891/`
  - 入力は `data/4891-match001-v1/`
  - 教師は `data/mono_scene_fm/match001-v1/teacher/`
  - 特徴はローカル XFS の `/var/tmp/$USER/mono_scene_fm_features/<版>/`

## 次の実験

- [E003](experiments/E003.md) → [E009](experiments/E009.md) → [E007](experiments/E007.md)・[E008](experiments/E008.md) → [E004](experiments/E004.md) → [E005](experiments/E005.md)。E006 は予算が残れば行う。
- 評価・動画の 3 時間を含めて約 40.2 GPU 時間を見込み、残りを約 8.4 時間超える。E003 の同時実行（1 ジョブ内で 3 本）の実測で見直し、超える分は本人が決める。予算を超えて進めない。
- 各 run の生成 seed 0 で同じ 3 例（`clip_045-cam0`・`clip_033-cam2`・`clip_024-cam1`）を使い、入力・教師・各手法の動画を同期してボードで比較する。

## 最終testの事前登録

[E002 の事前登録](experiments/E002.md#事前登録した評価)の最終 32 万更新の評価は未実施。以後の 3 万更新は val 曲線を見て決めたため、val は開発用の値とする。最終 test は開かない。
