# 固定 val の RL readiness 生成

`rl_readiness generate` は A1 848件と DB QA 419問で、#4018 の vLLM rollout と
同じ条件で completion を生成する。固定した入力の SHA-256 と pilot・smoke の
質問 ID は [val manifest](val_manifest.json) に記録する。

## 生成条件 v1

[M2 GRPO の設定](../rl/m2-thinking-grpo.json) と
[rollout のリクエスト構築](../rl/rollout_generation.py) に従う。思考あり、
temperature 0.7、top-p 0.8、top-k 20、repetition penalty 1.0、
presence/frequency penalty 0、最大生成 1,024 token、最大文脈 8,192 token。
EOS は固定したモデル資産に従う。A1 と `contact_a1` 型の DB QA には
`submit_contact` をテンプレートで提示する。他の DB QA はモデル標準テンプレートを
使う。全問で制約なしの sampling を行う。

A1 の映像は混合 SFT と同じカメラ選択（seed 3696、明治は2〜4視点）と
フレーム契約を使う。DB QA は公開済みの固定 val バンドル（v1）を対象に、
設問集合と動画メタデータを照合する。v1 の NumPy オブジェクト配列は
JPEG のバイト列を取り出して元の符号化と照合し、共通の JPEG デコーダーへ渡す。
設問ごとに n-way リクエストを発行する。基準 seed と質問 ID は既存の
`candidate_seed` でリクエスト seed に変換し、vLLM は各サンプルの番号を
リクエスト seed に加える。

## 実行

meiji-ia では [LSF の排他 GPU ジョブ](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md)
で vLLM 0.34.0 の環境から実行する。`--checkpoint` を省略すると固定 snapshot の
未学習 M2 を使う。統合重みの指定は [照合手順](../evaluation/README.md#merged-checkpoints)
に従う。

```bash
python -m src.tasks.event_vlm.rl_readiness generate \
  --dataset "$val_root/event-vlm-sft-v1" --inputs "$val_root" \
  --db-qa-jsonl "$val_jsonl" --db-qa-bundle "$val_bundle" \
  --cache "$hf_cache" --seed 0 --subset smoke --output "$output"
```

`--subset full` と `pilot` は N=64。pilot は事前に固定した A1 64件と DB QA
各問種4問の48件。質問 ID は `event_vlm.rl_readiness.pilot.v1`、NUL、質問 ID を
連結した UTF-8 バイトの SHA-256 昇順で選び、DB QA は問種ごとに選んだ。
`smoke` は pilot 内の A1 2件と DB QA 2問で N=8。各集合の質問 ID digest は
タスク名をキーとし、ID をソートした配列を値とする compact JSON の SHA-256。
使用できる split は `val`。

## 保存と再開

- `run_request.json` は生成条件の版、manifest と選択した質問 ID の digest、
  model files digest、基準 seed、サンプル数、使用したライブラリの版を固定する。
- `completions.jsonl` は1行1 completion。A1 の `question_id` は候補 ID、
  DB QA は設問の `question_id`。各タスク内を ID 順に処理し、サンプル番号
  `0..N-1` を `group_index = sample_index // 8` でグループに分ける。
  `prompt_token_ids_sha256` は vLLM が返した prompt ID の整数配列を UTF-8 の
  compact JSON にした SHA-256。生成 `token_ids` は vLLM の返却列そのままで、
  返却された stop token を保持する。`text` は #4018 と同じく
  `<|im_end|>` と `<|endoftext|>` を除く。`truncated` は
  `finish_reason == "length"` で判定する。
- `run_stats.json` は生成 token 数、質問単位の prompt token 数、打ち切り件数、
  試行ごとの生成・初期化・経過時間、nvidia-smi の VRAM ピーク、vLLM の初期化時に
  確定した KV cache の token 容量とブロック数を保存する。全行の保存後に completion ファイルの SHA-256 と
  `completed` を記録する。

同じ引数と出力先で再開できる。質問ごとに flush し、保存済みの質問とサンプル番号を
照合する。未完の末尾行は書き直し、最後の質問が途中なら同じ seed で再生成して
保存済み行との一致を確認する。重複、途中の欠測、入力の変更はエラーにする。
