# #3478 M5（Qwen4-35B-A3B）の追加（親の指示）

子 issue #3478 の本文が、仕様と受入条件の正本である。根拠は 2 つ。
- 人間の判断と親の解釈: #2750 の 2026-12-04 のコメント
- 回答の形式（tool call）の背景: #3474

## 先に読むもの

- #3474 の draft PR #3477 と、その base の #3388 の draft PR #3473
  - このタスクの worktree は、#3477 の HEAD `35fe9552` から作られている。
  - PR の base は #3474 の branch にする（`Closes #3478`）。
  - 上流に新しい commit が入ったら取り込み、積んだ境界の commit を記録する。
- `src/tasks/event_vlm/evaluation/` の README とランナー
- `.agents/skills/tennis-meiji-ia/`（SKILL.md と references）
  - gpu キューは `JL/H=1` なので `-n 1` で投入する。
  - login shell は csh なので、`ssh meiji-ia 'bash -s' <<'EOF2'` の形で実行する。

## 親が確かめた事実（2026-12-04）

**モデル**
- `Qwen/Qwen4-35B-A3B`、revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`、Apache-2.0、gated ではない。
- architecture は `Qwen4MoeForConditionalGeneration`（`model_type` は `qwen4_moe`）。
- パラメータは BF16 で約 56.8B（本体 35B、n-gram 埋め込み 20B、MTP 2B）。
- tokenizer は参照実装（`trust_remote_code`、`tiktoken`）を推奨している。`tokenizer-compat/` の Jinja は互換用で、token ID が違いうる。
- 思考の制御は `reasoning_effort` の `xhigh`、`high`（既定）、`low`、`off`。`enable_thinking=False` は `off` と同じ。
- `generation_config.json` は temperature 1.0、top_p 0.95、top_k 20、eos [248046, 248044]。

**vLLM**
- v0.34.0 と main には、`Qwen4ExpFor…` だけがあり、`Qwen4MoeFor…` はない。
- 対応は未マージの PR vllm-project/vllm#71659 にある。この PR の内容:
  - Qwen4Exp の実装の上に作られている。
  - `qwen4` の reasoning と tool の parser を含む。tool call は Qwen3-Coder の XML 形式。
  - n-gram 埋め込みは engram（`ple_layer_ids`）として扱う。
- recipe（vllm-project/vllm#71737）について:
  - 専用イメージ `vllm/vllm-openai:qwen4` を使い、pip は使わない。
  - 対応ハードウェアに A100 はない（H100 は supported）。
  - NVFP4 の KV cache は SM89 以上でだけ使える。

**meiji-ia**
- GPU は A100 80GB PCIe（SM 8.0）、driver 570.195（CUDA 12.8 まで）。
- podman 4.9.4 がある（docker は podman の互換）。
- host のメモリは 376 GB、CPU は 40、`[local path]` の空きは約 15 TB。

## 進め方

### 1. 重み（CPU で行う）

- meiji-ia の共有の HF cache に、固定 revision で取得する。
- LFS の SHA-256 で照合する。
- WSL には一切置かない。

### 2. 推論の経路を決める（CPU での調査を先に行う）

**第一候補: vLLM の Qwen4 MoE 対応**
- 専用イメージを podman で使うか、#71659 を固定 commit で別の環境にビルドするかを、次の観点で比べる。
  - CUDA の版と driver 570 の互換
  - SM80 で動く kernel があるか（QSA の sparse attention と indexer、GDN、MoE）
  - LSF のジョブの中で GPU を使えるか
- M1〜M4 の環境（vLLM 0.34.0）は変えない。M5 の環境は `[local path]` などの別の場所に作る。

**メモリ**
- BF16 で載るかを見積もる。n-gram 埋め込みを CPU に置く engram を使ってよい。
- 重みの量子化はしない。

**第二候補: transformers**
- vLLM の経路が A100 で動かないと分かった場合の候補。`qwen4_moe` は transformers の main にあり、固定 commit で使う。
- このときは、GPU の本番に進む前に `needs_parent` で返す。
  - 速度の見積もりを添える。
  - M2〜M4 とエンジンが違う点も書く。

### 3. 実装

- ランナーに M5 を加える。
  - 生成の設定は #3478 の本文のとおり、M4 と同等にする。
  - 思考の effort は `xhigh` を明示し、実際に適用された chat_template_kwargs を記録する。
- 共通の tool のモジュールに、`qwen4` parser の経路を加える。
- 評価用と学習用のプロンプトの token の一致を、M5 の tokenizer でも示す。
- 静かなフォールバックを入れない。
- 関連 pytest、pre-commit、push 前の規約テストを通す。
- draft PR を作る。

### 4. GPU

**投入のしかた**
- 1 ジョブずつ `-n 1` で投入する。
- #3388 と #3474 の測定のジョブが先に投入されているので、LSF の順番に任せる。
- 他の利用者のジョブが PEND のときは、割り込まない。

**順番**
1. 起動と 4 件のスモークを行う。
   - 本番前の関門を確かめる: 停止 token で止まる、無意味な繰り返しがない、特殊 token が残らない。
   - あわせて、ピーク VRAM、起動の時間、実際の設定を記録する。
2. 関門を満たしたら、#3388・#3474 と同じ 64 件で 4 つの条件を測る。
   - 条件: 非思考・自由生成、非思考・tool call、思考・自由生成、思考・tool call
   - 同時実行数・バッチ上限・MTP は、測って最速を選ぶ。人間の判断で、評価は常に速く終わる構成にする。

## 停止条件

次のどれかに当たったら、観測した結果を添えて `needs_parent` で返す。
- vLLM の経路が A100 で動かない（第二候補に進む前に返す）
- BF16 で載らない
- 関門を満たさない（生出力の例を添える）
- VPN が切れて SSH できない
- 上の分岐にない失敗

## 守ること

- 認証情報を、コマンド・ログ・記録に出さない。
- parent-sessions の運用記録（`worker-logs/*[local path]` など）は表示しない。
- 公開する記録では、ホストを `meiji-ia`、個人のパスを `$USER` と書く。
- test のデータはサーバーに送らない。
- 他の利用者の LSF ジョブに触れない。
- 長い待ちは local job で行い、SSH が切れても監視が終わらないようにする。

## 返すもの

64 件の結果がそろったら、`needs_parent` で返す。val 全件の本番は、人間の判断の後に行う。

最終メッセージに書くもの:
- HEAD
- 推論の経路と環境（イメージやビルドの commit、CUDA、版）
- 実際の設定（`SamplingParams`、chat_template_kwargs、停止 token、engram）
- ピーク VRAM
- 4 つの条件の 64 件の指標表（由来別と全体）
- `parse_error` の内訳
- 速度
- 生出力と指標の SHA-256
- val 全件の所要の見込み
- 費用（GPU 時間、セッションの token）
