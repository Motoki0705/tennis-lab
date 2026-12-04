# 再開: 生成の経路を vLLM の標準に寄せる（人間の判断）

親がいったん止めて、同じセッションで再開した。

人間の判断（2026-12-03、原文）:

> じゃあ、おすすめの構成でいきたいと思います。

親が提案し、人間が採用した構成は次のとおり。#3388 の本文（範囲と受入条件）も更新した。

1. **生成は OSS の標準の経路に寄せる。**
   - vLLM が対応するモデル（M2・M3・M4）は、vLLM の標準の chat 生成を基準の経路にする。
   - chat template・停止 token・decode はモデル付属の標準に従い、自前の上書きは最小にする。
   - vLLM に対応しない M1 は、transformers の公式の使い方で評価する。
2. **入力と採点は自前で持つ。**
   - 入力は、フレーム抽出・視点・質問文（`prepare_chat(row, "a1", for_training=False)`）。
   - 採点は、今の厳格な JSON 採点。書式を緩めた採点は入れない。
3. **制約付き生成**（JSON スキーマ）は、今回は入れない。A0 の主の結果が出たあとに、人間が別パターンとして追加するかを決める。

前回の指示（`e1f-3388-fix-pipeline.md`）の観測（M1・M2 の停止 token、M3 の transformers の崩れ、照合の基準）は、そのまま有効である。直し方を、次のように置き換える。

## 生成の経路

**M2・M3・M4（vLLM）**
- vLLM のオフラインの chat 生成（`LLM.chat` など、chat template を vLLM が適用する標準の入口）を使う。
- 次の上書きはやめる:
  - `skip_special_tokens=False`
  - 自前で組み立てた `stop_token_ids`
- 停止 token と decode は vLLM の既定に任せる。既定では、tokenizer の `eos_token` と `generation_config.json` の `eos_token_id` を使い、特殊 token を除いて decode する。
- 実際に使われた停止 token の集合を、モデルごとに記録する。
- サンプリングの設定:
  - **非思考モード:** 明示的に `temperature=0`（貪欲法）にする。vLLM はモデルの `generation_config.json` の既定（M4 は temperature 1.0 など）を自動で使うことがあるので、必ず上書きする。
  - **M4 の思考モード:** モデルの `generation_config.json` の値を使う。
  - 実際に適用された `SamplingParams` をすべて記録する。
- 思考の切替は `chat_template_kwargs`（`enable_thinking`）だけで行う。
- 動画の渡し方（フレーム、fps、視点の順）は自前の入力の定義に従う。
  - vLLM の標準の入力形式（chat メッセージの動画・画像）で渡す。
  - フレームの抽出と再標本化は自前で行い、vLLM 側で別の再標本化が起きないようにする。起きる場合は、その設定を記録する。

**M1（transformers）**
- モデルカードの公式の使い方（`processor.apply_chat_template`、`generate`、`batch_decode(..., skip_special_tokens=True)`）に沿う。
- 停止 token には、chat template の会話終端（`<|im_end|>` など）を含める。
  - 公式の設定に含まれていなければ、tokenizer の `eos_token` と chat template から明示的に加え、その根拠を記録する。
- バッチでは、左 padding と attention mask を公式の方法どおりにする。

**transformers の経路を M2〜M4 でどう扱うか**
- A0 の本番では使わない。
- 将来の checkpoint を vLLM で読めない場合に備えて、コードは残してよい。ただし、M3 の崩れの原因が特定できるまでは、M3 の transformers は使えないものとして記録する。
- M3 の崩れの調査は、M1 の transformers の修正に関係する範囲（padding・結合など共通の処理）に限る。
- vLLM と transformers の出力の照合は、本番の関門にしない。

## 本番前の関門（モデルごと、変えない）

短い検証の生出力を、本番の前に目で確かめる。進むのは、次の 3 つをすべて満たす場合だけ。

- 生成が停止 token で止まっている（非思考モードで `finish_reason=stop` が 95% 以上）。
- 同じ文字や token の無意味な繰り返しがない。
- 生出力に特殊 token が残っていない。

満たさない場合は、本番に進まずに `needs_parent` で返す。そのときは、生出力の例を添える。

## 進め方

1. 上の経路で、M1〜M3 の短い検証と関門を通す。
2. 同じ commit で、M1〜M3 の本番をやり直す。
   - 以前の本番（LSF 3473〜3475）の出力は消さない。knowledge には「停止 token の欠陥で無効」と記録する。
3. M4 の非思考モード、M4 の思考モード（`e1e-3388-m4-thinking.md` と `e1f` の補足に従う）の順に進める。
   - 思考モードで打ち切られたものは、`truncated` として別に集計する。
   - `reasoning_effort` などの追加の切替は使わない。

前回までの指示（val だけ、`-n 1`、GPU の待機、停止条件、WSL での禁止事項、返すもの）は変えない。最終メッセージでは、モデルごとに採用した経路と、実際の停止 token・`SamplingParams` を表にする。
