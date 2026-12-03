# #3307 の具体指示: multiview-v6 で消失と向きを再生・採点する評価の入口

担当は子issue #3307。受入条件は #3307 の Acceptance checklist、固定条件の正本は親 #3277 本文の「指標」「Baseline」「評価方法」「変更範囲」。最初に両方を読むこと。

## 背景
- #3277 は research-session の試験運用で、#2743 を引き継ぐ研究。評価コードは探索中に変えない合意なので、探索前にこの子で評価の入口を main に固定する。
- #2743 の比較・採点は次の2か所にあり、v5 の入力を前提にしていた。
  - knowledge の再現用スクリプト: `knowledge/runs/run-meiji-player-motion-ablation/`（`repro.md`・`repro.sh`・`replay/`・`run.json`）。
  - `src/tennis_scene/evaluation/body_placement/`（`replay.py`・`heading.py`・`metrics.py`・`stages.py`）。
- v5 の入力の一部は、別の場所に置かれたtrackingとS0 traceだった。場所は `run.json` の `inputs` にあり、メインcheckout配下の `.worktree-outputs/` を指す。
- D0の評価manifestは `knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json`（SHA-256 `6cd26882…`）。split 47/11/11 は v6 と69 clipすべてで一致することを親が確認した。
- multiview-v6 は `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6`。
  - manifest SHA-256 は `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955`。
  - 各clip行の `body_stages` に、身体の各段（身体入力・代表視点・HMR2・GVHMR・身体配置・組立）の実行キーと生成commitがある。
  - `tracking` に T2 追跡の成果物（`scene/components/.../multiview_tracking.json`）の場所がある。
  - #2882 の担当親によると、身体配置と組立をCPUで再実行する入口がある。
  - データは `data/` 配下にあるので、worktree からはメインcheckoutの実パスを指定する。

## 作るもの
1. **v6 用のCPU再生と採点の入口**（main の CLI またはモジュール）。
   - v6 の段階別成果物から、現在のcheckoutのコードで身体配置・組立をCPU再生する。採点の対象は D0 の評価manifestの clip と split。
   - **比較の基準**: 同じ再生経路で基準commitのコードを再生した結果にする。コードを変えないcheckoutでは、全指標の差が厳密に0になること。
     - 公開済みの v6 SceneResult と再生結果の違い（mask・理由コード・root位置など）は別に集計し、PR本文に書く。公開物は CUDA で作られており、CPU再生とは数値が一致しない可能性があるため。
   - **主指標**: mesh可用率・消失区間数・幾何参照との135°以上の差のframe数・heading P95。定義は #2743 と同じ（`heading_score_mask` の強い幾何参照、左右交換の疑いがある行の除外、結合キー）。
   - **副指標**: 親 #3277「指標」の項目。
   - **判定**: clip単位のペア付きbootstrap（1万回、2.5/97.5分位、seed 2855）で差の95%区間を出す。親 #3277 の採否規則を、機械可読の出力（JSON）とあわせて判定する。
   - 実験ワーカーが同じ入口で候補を評価できるよう、使い方を対象ディレクトリの README に短く書く。
2. **v6 の幾何参照**: validation 11 clip だけを作る。test の参照は作らない（最終testの時点で同じコードで作る）。参照配列は #2743 と同じ形式で SHA-256 を記録する。
3. **testの誤用防止**:
   - test split の採点と test 参照の作成は、事前登録ファイル（候補の実験ID・実行commit・採否規則・評価コマンド）を明示しない限り拒否する。
   - 拒否と許可の両方を自動テストで確かめる。
4. **移植の確認（v5 parity）**: v5 の入力に対して #2743 の E0 validation の主指標と副指標を再現し、`turn3-validation-summary.json` などの記録値との差を表にする。
   - 一致しない項目があっても、勝手に定義を変えない。原因を調べて報告し、`state: "needs_parent"` で返す。
5. **baseline**: v6 validation の baseline 値（全主指標・副指標、clip別の内訳）を測る。実行commit、評価コマンド、参照のSHA-256とともにPR本文に記す。

## 守ること
- **test split の採点・参照作成・集計は一切しない。** v6 でも v5 でも同じ。テストでは小さな人工データを使う。
- 採点の定義と閾値は変えない。#2743 と食い違う箇所があれば理由を書いて親に返す。
- v6・v5 の公開物、D0 の評価manifest、選手GTは書き換えない。
- GPU は使わない（`CUDA_VISIBLE_DEVICES=` とし、CPU は #2743 と同じくスレッド数を固定する）。
- 再利用が見込める部品は `src/utils` か評価ディレクトリにまとめる。knowledge の `replay/` スクリプトへの依存は残さない。
- 長いCPU実行（全clipの再生・採点）は、[CI・ローカルqueueの待機](.agents/skills/parent-session/references/workers.md#ciローカルqueueの待機) のローカルjobとして起動する。job ID を `kind: "local"` で宣言して終了し、結果を受け取ったターンで集計する。

## 報告
- PRは日本語で書き、`Closes #3307` と `Refs #3277` を入れる。
- PR本文には次を書く。
  - 受入条件ごとの証拠
  - 入口の使い方
  - v5 parity の表
  - v6 validation の baseline 値と、公開物との違いの集計
  - 参照のSHA-256
  - 実行したテストとその結果
  - 未確認事項
- 必要なローカル検証と pre-commit を通してcommitし、共通指示の規約テストを実行してからpushする。ready PR の番号・完全なHEAD・規約テストを含む検証結果を報告して、PR CI の完了前に `state: "done"` を返す。
