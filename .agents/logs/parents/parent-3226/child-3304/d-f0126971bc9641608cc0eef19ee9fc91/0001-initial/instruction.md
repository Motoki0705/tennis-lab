# 担当: 親 #3226 のF1（固定7本のE2Eを、改善前と改善後でGPUを使って比べる、#3304）

担当子issue #3304 の本文が、受入条件と固定条件の正本。先に、次の3つを読む。

- 親 #3226 の「全体方針・合意事項」と「進捗概要」
- C1のレポート（`knowledge/runs/run-i3228-scene-timing/report.md`）
- 各改善のPR本文（#3319、#3325、#3346、#3385、#3458）

## 比べる2つの版（親が決めた）

- 改善前: `4642dcf62d02dac6e4693ba6ea69aac9a8f00283`。最初の改善 #3319 のmerge commit `7101bc513` の第1親で、mainに入る直前の版。
- 改善後: 起動時の `origin/main`（親の起動時点で `fa8baeb78aa6550ba4e279cf3d661f33d3961cbc`。#3458 を含む）。実際に使ったSHAを記録する。
- 改善前の版は、`.claude/worktrees/` の下に、detachedの別worktreeとして作る（例: `parent-3226-issue-3304-baseline`）。
  - 出力・共有入力・venvは、[ローカルストレージの初期化手順](.agents/ops/storage_tier/README.md#worktrees-and-service) に従って用意する。
  - そのworktreeのコードは変更しない。

## 実行

- 実行の条件は #3304 の本文のとおり。固定7本、`run_video_batch` と多視点の経路、空のcomponent cache、専用の出力ディレクトリ。
- 両方の版で、推論記録を有効にする（`record_cuda=true`、`record_cuda_synchronize=false`）。
  - 改善前の版は、旧方式の採取（主プロセスのスレッド）で記録する。これは当時の本番の挙動なので、そのまま測る。
  - 短縮のうち #3450 の寄与が含まれることを、レポートに書く。
- CLI全体のwallとピークRSSは、外部からも採る。例: 包むシェルの時刻、`[local path]`。採取の方式の違いに左右されない値を、主な比較に使う。
- GPUは、共有training queueに `--resource all`・`--issue 3304`・`--provider codex` で投入する。
  - `TRAINING_QUEUE_DIR` は、メインのrepo rootの `.training_queue/` にする。
  - queue workerは稼働中なので、`start`・`serve` はしない。
  - 改善前と改善後は、できるだけ近い時間帯で、他のGPU jobと重ならないように実行する。両方を1つのjobに順に入れる形でよい。
  - 実行中のホストの負荷（loadavg、他のプロセスのCPU）を記録する。
- GPUの使用は、合計で約3時間を目安にする。C1の見積もりは、改善前が約6,200秒、改善後が約3,000秒。
  - 投入前に見積もりを出す。3時間を超えそうなら、投入せずに `needs_parent` で返す。
  - 投入したら、job IDを `waiting` の `queue` として宣言して終了する。

## 比較

- 同値性の基準と、正規化してよい値は #3304 の本文のとおり。
- 次の差は、親の判断で許容済み。正規化した項目と理由を一覧にする。
  - `body_placement` の solver の計時値
  - CLIP-ReIDの埋め込みの、#3321 による一度だけの変化
  - 版の違いによる `ball_events.provenance.code_commit` の差
- 基準を超える差が出た場合、または改善の不具合が疑われる場合は、修正せずに、根拠を添えて `needs_parent` で返す。
- 比較や集計など、CPUで長く走る処理は `tl parent-local-jobs start` で起動し、job IDを `waiting` の `local` として宣言する。
  - マシンのメモリは他の親と共有なので、CPU枠とメモリの見積もりを正しく付ける。

## 記録

- 結果はknowledgeのrunノードにする（[knowledge-control](.agents/skills/knowledge-control/SKILL.md)）。記録専用のready PRにする（`Closes #3304`、本文は日本語）。
- PR本文に書くもの:
  - 両方の版のcommit
  - job ID
  - wallの表（標準・多視点・合計、stage別の内訳）
  - GPUの実稼働率
  - ピークRSSとVRAM
  - 同値性の表
  - C1の模擬との差と、その理由（C1のCPU時間に旧方式の採取の負荷が含まれる点を含める）
- マージの直前に最新のmainを取り込む。`kg_validate.py --check-summary --base-ref origin/main` で、`.sequence` の重複がないことを確かめる。

## 最終報告

- wallの比較（標準・多視点・合計）と、C1の模擬との差
- 同値性の結果
- PR番号とHEAD
- 残る確認事項
