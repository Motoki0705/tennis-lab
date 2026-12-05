# #3585 M2（Qwen3.5-4B）の A0 評価と A1 LoRA 学習（親の指示）

子 issue #3585 の本文が、仕様と受入条件の正本である。根拠は人間の判断（#2750 の issuecomment-7436534631）。

## 先に読むもの

- #3445 の最後のコメント（中断の記録）と PR #3452 の差分・README（`src/tasks/event_vlm/sft/training/README.md`）
- `src/tasks/event_vlm/evaluation/README.md`（tool call の経路、M4・M5 の思考の設定）
- `.agents/skills/tennis-meiji-ia/`（SKILL.md と references。gpu キューは `JL/H=1` なので `-n 1`）、`.agents/skills/tennis-drive/SKILL.md`
- knowledge の `event_vlm` の M4・M5 の A0 ノード（#3506、#3478）
- サーバーの準備（val の梱包、重み、vLLM の環境、学習の環境）は、#3388・#3474・#3445・#3478 のものを使う。重みが既にあれば再ダウンロードしない。

## 土台

- この worktree は PR #3452 の HEAD `e19cf055` から作っている。最初に `origin/main` を取り込む（#3479 の M5 評価が入っている）。
- このタスクの PR は、#3452 の commit を含めて main へ出す（`Closes #3585`）。#3452 と #3445 は触らない。

## 固定の条件

- `Qwen/Qwen3.5-4B`、revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- tool call の経路（`submit_contact`）と、厳格な採点
- val（848 件）だけ。test は使わず、サーバーにも送らない。
- 速度: 常に最速の構成にする。標準より速い構成は、計測の根拠を添えて採用する（採点・入力・生成の意味を変えない範囲に限る）。

## 1. コード

- 評価の思考モードの「M4 と M5 だけ」のガードを、M2 も受け付けるように変える。
  - M2 の tokenizer・chat template から、思考の開始・終了 token と、`<[local path]>` の後に `<tool_call>` へ移る区切りを確かめ、固定値として照合するテストを入れる。
  - effort などの思考の引数が M2 の template に無い場合は、template の既定で動かし、その事実を記録する。
- 学習コードをモデル別の設定（M2・M4）に一般化する。
  - モデルの選択が一意に決まり、未対応のモデルは明示エラーにする。静かなフォールバックは入れない。
  - M2 の LoRA の対象（言語部の attention と MLP）を、M2 の構造から確かめる。視覚エンコーダは凍結する。
  - M2 用の学習設定を追加する。出発点は `m4-a1.json`（rank 16、alpha 32、dropout 0.05、学習率 1e-4、warmup 0.03、実効 batch 16、3 epoch、seed 0）。比較のため、ハイパーパラメータは変えない。速度のための micro-batch と勾配蓄積の組み合わせは、実効 batch 16 を保って変えてよい。
  - 評価と学習でプロンプトの token が一致し、非思考の教師の token 列が評価の文法で受理されることを、M2 でもテストで示す。
- pre-commit、関連 pytest を通す。

## 2. A0 評価（val 848 件）

**非思考**: `enable_thinking=False`、`temperature=0`。

**思考**: M4・M5 と同じ方針にする。
- `generation_config.json` のサンプリング、seed 0、生成上限 65,536、上限で終わらなかったものは `truncated` として数える。
- コンテキストは「最長の入力 + 65,536」以上。同時件数とバッチ上限は、KV の容量と短い計測で最速のものを選ぶ。起動時に KV 容量が同時件数分あることを確かめる。

**関門（各条件 4 件の短い検証）**
- 停止 token で終わる。`submit_contact` を 1 回だけ呼ぶ。
- 思考では、`<[local path]>` の後の区切りが template と一致する。
- 特殊 token の残りや繰り返しがない。
- 満たさなければ本番に進まず、生出力の例を添えて `needs_parent` で返す。

関門を通ったら、非思考、思考の順に本番を投入する。逐次保存と再開を使い、実行した commit、重みの SHA-256、実際の `SamplingParams` と構造化出力の設定を記録する。

## 3. A1 学習

1. 最速の構成を短い計測で選ぶ（BF16、FlashAttention 2、micro-batch、gradient checkpointing の有無など）。秒／更新、token／秒、ピーク VRAM を記録する。
2. 短い学習と再開の確認をする。#3445 と同じ基準（再開後の loss、LoRA 重み、optimizer・scheduler・乱数の状態の一致）。
3. 本番の学習（3 epoch）。各 epoch の終わりの checkpoint を残す。1 つの LSF ジョブは 12 時間以内（`-W`）にし、checkpoint から続ける。

## 4. A1 評価と checkpoint の選択

- 各 epoch の checkpoint を、A0 の非思考と同じ経路・設定で val 848 件に対して評価する。
- 詳細分類の精度（全体）が最も高い checkpoint を A1 の結果とする。全 epoch の指標も表に残す。

## GPU とサーバー

- 投入は `-n 1`。投入の前に `nvidia-smi` と `bjobs -u all -q gpu` を確かめる。他の利用者のジョブには触れない。
- 他の利用者のジョブで合計 2 時間を超えて待つ場合は、`needs_parent` で返す。
- 監視ラッパーは、これまでどおり venv の Python 3.11 で起動する（ホストの Python 3.6.8 では動かない）。
- 処理の完了から 5 分以内に LSF ジョブが終わらなければ、自分のジョブを `bkill` して記録する。
- VPN が切れたり、WSL が再起動したりした場合: 投入済みのジョブは止めない。監視を再開できなければ、`needs_parent` で返す。
- 長いジョブは `tl parent-local-jobs start` で監視を起動し、job ID を `kind: "local"` で宣言して終える。結果を受け取ったターンで成否を確かめて次の段階へ進む。

## 停止して親に返す条件（`needs_parent`）

- 関門の不合格、宣言にない失敗、同じ段階で 2 回を超える再試行が必要なとき。
- 固定の条件（モデル、採点、データ、ハイパーパラメータ）を変える必要があるとき。
- A0 の思考で、打ち切り（`truncated`）が 10% を超えたとき。打ち切りの件数と思考の長さの分布を添える。

## 記録と返すもの

**記録**
- 由来別（`oracle_gt`、`upstream_pred`、`web_annotation`）の指標表に、M2 の A0（非思考・思考）、A1（各 epoch と選んだもの）、M4 の A0（#3506）、M5 の A0（#3478）を並べる。
- knowledge の run ノードとグループノード: 生出力と指標の SHA-256、速度、ピーク VRAM、GPU 時間、打ち切り・形式エラーの内訳、学習 token 数、checkpoint の保存先（サーバーと Drive）と hash。
- 番号の重複は、マージの直前に `kg_validate.py --check-summary --base-ref origin/main` で確かめる。
- 段階ごとの結果は、#3585 にコメントで残す。

**PR**
- PR 本文は日本語。`Closes #3585`。pre-commit、関連 pytest、push 前の規約テストを通して ready にする。

**返すもの**
- すべて終えたら `done` で返す。最終メッセージには、指標表、費用、未確認の点を書く。
