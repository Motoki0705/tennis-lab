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
- 実行中は [E001](experiments/E001.md)。特徴抽出の S1 で、分割 prefill が一括と一致しなかった（cosine 平均 0.666）。
  - 診断 `s1diag`（commit `50f153a`）は、#4759 の GPU ジョブが空くのを待って投入する。
  - 原因が分かるまで S2 と本番の抽出には進まない。
- 現在の best は未測定。[H001・H002](hypotheses.md) とも未検証。
- GPU 占有は約 0.47/40 時間（meiji-ia A100 80GB 1枚、並列1本、2027-01-04 まで）。トスの AI 提案は 75 件で約 11.9 万トークン。
- サーバーの配置（`/hpc_share/$USER/` 起点）:
  - 環境は `qwen4-4891/`
  - 入力は `data/4891-match001-v1/`
  - 教師は `data/mono_scene_fm/match001-v1/teacher/`
  - 特徴はローカル XFS の `/var/tmp/$USER/mono_scene_fm_features/<版>/`
- 本人の判断待ち:
  - FM の寸法（S2 の後）
  - フォールトした1本目のサーブのボールを教師に含めるか（現状は含む）
- 次の一手: `s1diag` の結果で (A) BF16 の増幅か (B) 履歴の欠落かを判断し、S2・本番の抽出に進むか修正する。

## 最終testの事前登録

固定条件 v1 では最終 test を開かない。評価は同一試合の val に限定する。学習前に更新回数と評価コマンドを固定し、最終 checkpoint の測定条件を記録する。
