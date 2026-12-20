# 固定 val の RL readiness 生成

`rl_readiness generate` は A1 848件と DB QA 419問で、#4018 の vLLM rollout と
同じ条件で completion を生成する。固定した入力の SHA-256 と pilot・smoke の
質問 ID は [val manifest](val_manifest.json) に記録する。

## 生成条件

[評価仕様](README.md#生成条件と対象) の生成条件で、共通の
[rollout リクエスト構築](../rl/rollout_generation.py) を使う。frequency penalty は
0で、EOS は固定したモデル資産に従う。既定は生成条件 v1。5120 tok の比較では
`--generation-profile event_vlm.rl_readiness.generation.v2` を指定する。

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

`--subset full`、`quarter`、`pilot` は N=64。pilot は事前に固定した A1 64件と DB QA
各問種4問の48件。質問 ID は `event_vlm.rl_readiness.pilot.v1`、NUL、質問 ID を
連結した UTF-8 バイトの SHA-256 昇順で選び、DB QA は問種ごとに選んだ。
`smoke` は pilot 内の A1 2件と DB QA 2問で N=8。各集合の質問 ID digest は
タスク名をキーとし、ID をソートした配列を値とする compact JSON の SHA-256。
使用できる split は `val`。

既定では2問ずつ vLLM に投入し、各問に適用する chat template と seed は元の
リクエストと同じものを使う。N=64 では最大128サンプルを同時に処理する。
`--question-batch-size 1` で1問ずつ処理できる。vLLM のスケジューリングが変わると、
同じ seed でも生成列が変わり得る。処理順が変わっても、保存順は質問とサンプル番号の順に揃える。
既定値の選定根拠は [#4370 の2問投入 pilot](../../../../knowledge/nodes/event_vlm/000055-run-i4370-m2-readiness-pilot-batch2.md) に記録した。

## 固定 val の約25%を使う quarter

`--subset quarter` は **317問の部分集合**。層ごとの目標を
`max(⌊val 件数 / 4⌋, pilot 件数)` とする。pilot 112問をすべて残し、各層の残りを
`4854`（抽出 seed の十進文字列）、NUL、質問 ID の順に連結した UTF-8 バイトの
SHA-256 昇順で補う。同値なら ID 昇順。生成 seed は抽出に影響しない。

| タスク | 出典・問種 | val | pilot | quarter |
| --- | --- | ---: | ---: | ---: |
| A1 | oracle_gt | 111 | 10 | 27 |
| A1 | upstream_pred | 129 | 11 | 32 |
| A1 | web_annotation | 608 | 43 | 152 |
| A1 計 | | 848 | 64 | 211 |
| DB QA | bounce_within_fixed_window | 27 | 4 | 6 |
| DB QA | contact_classification | 109 | 4 | 27 |
| DB QA | interval_shot_count | 10 | 4 | 4 |
| DB QA | landing_line_call | 33 | 4 | 8 |
| DB QA | net_split_time_comparison | 39 | 4 | 9 |
| DB QA | net_zone_player_count | 55 | 4 | 13 |
| DB QA | point_terminal_cause | 10 | 4 | 4 |
| DB QA | point_winner_side | 11 | 4 | 4 |
| DB QA | same_player_pair_comparison | 32 | 4 | 8 |
| DB QA | serve_result | 15 | 4 | 4 |
| DB QA | shot_course | 38 | 4 | 9 |
| DB QA | shot_to_bounce_duration | 40 | 4 | 10 |
| DB QA 計 | | 419 | 48 | 106 |

[抽出処理](manifest.py) は元の val manifest を保ち、生成・entropy・採点で
val の出典と問種からリストを再構成する。`question_ids_sha256` を
`d8d8c3df984efdfa105ce713c03725907eac549d88417d5be9faac3f7e84292b`
と照合し、生成時に Git checkout の `git_commit` も記録する。A1 は49クリップ
（最大12問）、DB QA は11ポイント（最大22問）。クラスタの大きさは均等でなく、
少数問種では pilot を残すため抽出率が25%を超える。集計は選択問の単純平均である。

GPU 投入前に vLLM の環境で次を実行し、317問すべてで
`prompt_tokens + 1024 <= 8192` を確認する。`--subset` 指定時は生成器と同じ
入力を使う。プロンプト一覧と digest は出力 JSON に残り、超過時は終了値2になる。

```bash
CUDA_VISIBLE_DEVICES="" python -m src.tasks.event_vlm.rl_readiness check-prompt-budget \
  --subset quarter --generation-profile event_vlm.rl_readiness.generation.v1 \
  --dataset "$val_root/event-vlm-sft-v1" --inputs "$val_root" \
  --db-qa-jsonl "$val_jsonl" --db-qa-bundle "$val_bundle" \
  --cache "$hf_cache" --output "$prompt_budget_json"
```

## 保存と再開

- `run_request.json` は生成条件の版、manifest と選択した質問 ID の digest、
  model files digest、基準 seed、サンプル数、使用したライブラリの版を固定する。
  `question_batch_size` は同時投入する問数を表し、省略時は1問ずつの記録を示す。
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

同じ引数と出力先で再開できる。複数問を同時投入する場合は、投入単位の全行を
flush・fsync してから `run_stats.json` で確定する。中断時に確定記録より後ろにある
行は、同じ投入単位の再生成で置き換える。1問ずつ処理する場合は、最後の質問が途中なら
同じ seed で再生成して保存済み行との一致を確認する。旧 run は `--question-batch-size 1`
で再開する。確定済み行の重複、欠測、入力の変更はエラーにする。
