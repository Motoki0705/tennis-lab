# Event VLM RL readiness 評価仕様 v1

集計仕様は `event_vlm.rl_readiness.v1`。同一チェックポイント・生成条件で得た固定 val の確率的サンプルから、正答率、正答への到達範囲、回答の多様性、GRPO が更新に使える群の割合を測る。合意と実行範囲は [#4327 の要件合意](https://github.com/Motoki0705/tennis-lab/issues/4331#issuecomment-7614553097) を参照。

## 生成条件と対象

生成コマンドと保存・再開の手順は [固定 val の生成](GENERATION.md) を参照。

`event_vlm.rl_readiness.generation.v1` は #4018 Run A/B の [`m2-thinking-grpo.json`](../rl/m2-thinking-grpo.json) と [`rollout_vllm.py`](../rl/rollout_vllm.py) に対応する。`enable_thinking=True`、temperature `0.7`、top_p `0.8`、top_k `20`、repetition_penalty `1.0`、presence_penalty `0`、最大生成 `1024` token、コンテキスト上限 `8192` token を使う。文法制約をかけず、A1 と DB QA の `contact_a1` には `submit_contact` を提示する。映像入力の構成と chat template は RL rollout の経路に合わせる。run 単位で engine、モデルとモデルファイル digest、入力 manifest、基準 seed とプロファイル版を記録する。各問の seed は基準 seed と問 ID から決定的に導出する。

`event_vlm.rl_readiness.generation.v2` は [#4451 の RL rollout](https://github.com/Motoki0705/tennis-lab/issues/4451) と同じ最大生成 `5120` token、コンテキスト上限 `11920` token を使う。v2 の採点要約では打ち切り率、出力長の分布、コンテキストで実効上限が下がった問数を `generation_diagnostics` に保存する。

標準は N=64、G=8。サンプル番号 `8g` から `8g+7` までが group `g` になり、問ごとに8群を得る。同じ回答が出たサンプルも生成順の位置を保つ。比較ではモデルごとに同じ manifest、N、生成条件、seed を使う。

| val 入力 | 固定件数・SHA-256 |
| --- | --- |
| `event-vlm-sft-v1` A1 manifest | 848問、`e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db` |
| `db_qa.v2` val JSONL | 419問・12問種・11ポイント、`65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543` |
| DB QA の映像 bundle manifest | `37ded341706cb01cc00e0696ac8c30099d9f7a6a88e3460661f7fc202c1bea5c` |

pilot は事前固定した A1 64問、DB QA 48問（各問種4問）の部分集合。[quarter](GENERATION.md#固定-val-の約25を使う-quarter) は pilot を含む A1 211問・DB QA 106問の層別部分集合。DB QA の旧426問は作成途中の集計で、419問を固定する。分割は `val` と既存学習の再解析用 `train` を扱い、`test` は入口で拒否する。

## 生データの契約

`completions.jsonl` は1行1生成。`question_id`、`task`（`a1` または `db_qa`）、`split`、`sample_index`（0から N−1）、`group_index`、`text`、`token_ids`、`finish_reason`、`truncated`、`prompt_token_ids_sha256`、`prompt_token_count` を持つ。vLLM が返却した stop token ID は保存し、返らなかった token は補わない。生成長はこの配列の長さ。`text` は #4018 の rollout と同じく `<|im_end|>` と `<|endoftext|>` の制御文字列を除いたもの。`finish_reason` は `stop` または `length` で、`length` のときだけ `truncated=true`。prompt token 列の digest は UTF-8 で空白を入れずに直列化した JSON 整数配列の SHA-256。

同じディレクトリの `run_request.json` に `generation_profile_version`、`manifest_sha256`、`model_files_sha256`、`seed`、`split`、`samples_per_question` を持つ。固定 val の生成器は `subset` と `question_ids_sha256` も記録する。採点時はタスクごとに ID を昇順にした `{"a1":[...],"db_qa":[...]}` の正規 JSON の digest を照合する。[共通スキーマ](records.py)

評価は固定された1 run と manifest から得た参照付きの選択問を入力にする。選択問と completion を `(task, split, question_id)` で結び、サンプル位置の重複・範囲外・欠測、問内の prompt digest と長さの不一致を拒否する。`run_stats.json` を伴う場合は完了状態と completion ファイルの digest も照合する。同じ問で同じテキストが出ることは許容する。生成条件、N、split、subset が異なる結果はそれぞれの run に保存する。読める completion が全て揃った後で指標を作る。

## 採点と分母

- A1 は [`evaluation/scoring.py`](../evaluation/scoring.py) の厳格な `submit_contact` 採点に接続する。大分類は `kind` 一致、詳細分類は `(kind, subtype)` 一致。どちらも教師の `status=resolved` が対象で、全 val は816問、quarter は204問。完全一致は `(status, kind, subtype)` の一致を全 val では848問、quarter では211問で測る。
- DB QA は [`score_answer`](../db_qa/scoring.py) の型付き採点を全 val では419問、quarter では106問に使う。`contact_a1` 問は `submit_contact` を検査して JSON に変換して渡す。
- 全問題で [`score_completion`](../rl/rewards.py) の階層報酬と内訳を保存し、A1 は大分類と完全一致の評価側・報酬側の比較件数と不一致件数を出す。評価側は `length` でも末尾まで構文が成立している回答を採点する。打ち切り時の報酬は常に0で、回答カテゴリは `truncated` とする。
- 失敗カテゴリは `truncated`、`think_unclosed`（`</think>` が一意の終端として成立しない）、`parse_error`（ツールや回答の構文・型違反）、`invalid_label`（`submit_contact` の値がラベルの契約に違反）の順に判定する。型付き DB QA の enum は許容値外も既存採点器の `parse_error` に従う。構文失敗率には思考境界の失敗と採点器の `parse_error` を数え、打ち切り率とは独立に出す。
- 正規化カテゴリは A1 大分類が `kind`、詳細と完全一致が `(status, kind, subtype)`。大分類で `no_event` と `unresolved` が出た場合はその status を保持する。DB QA は `score_answer` が返す正規化した enum、整数、未丸めの解析値から秒を 0.125 s 刻みへ最近接丸めした値（同距離では偶数刻み）、または contact の3要素。合法な `no_event`、`unresolved` も有効回答に含む。失敗は `['failure', <カテゴリ>]` で表す。

## 指標と不確実性

各問の対象サンプル数を N、厳格採点による正答数を c とする。構文失敗・打ち切りを含むすべてのサンプルを分母に含め、評価対象の問を同じ重みで平均する。

| 指標 | 質問内の計算 |
| --- | --- |
| pass@1 | `c/N`。確率的 sampling の期待正答率。 |
| pass@64 | `1 − C(N−c, 64) / C(N, 64)`。N≥64 が必要で、N−c<64 の項は分子が0。N=64 では正答が1回以上ある問を数える。 |
| Cover@τ | `c/N >= τ` の割合。閾値は `0.05, 0.10, 0.25, 0.50, 0.75, 0.90`、標本正答率の刻みは `1/N`。N=64 では `Cover@(1/64)` が pass@64 と一致。 |
| Answer-level entropy | 正規化カテゴリの経験頻度 `f` から `−Σ f ln f`（nats）。全サンプル版と、有効回答に条件付けした版を出す。有効回答が0件の問では条件付き値を `null` とし、有効回答数と平均に寄与した問数も保存。 |
| Token-level entropy | 各生成位置で、未加工 logits の語彙全体の softmax から `−Σ p ln p`（nats）。HF teacher forcing で生成時の prompt token 列を照合する。prompt、映像入力、padding は除外。生成位置 → completion → 質問の順に平均し、全体、思考部、最終回答部を出す。 |
| Zero-Variance Rate | 固定 G=8 群の階層報酬を [`compute_group_advantages`](../rl/grpo.py) へ渡し、標準偏差 `< 1e-6` で skip となる群の割合。対象は選択した subset の全問。skip 群を全報酬1（全正解）、全報酬0（全不正解）、その他（部分報酬同値）に数える。補助の `binary_zero_variance_rate` は A1 完全一致・DB QA 正誤による0/1報酬で同じ群を測る。 |

集計には全体・タスク別（`by_task`）・A1 と DB QA 各採点モード・出典・真の大分類/詳細クラス・DB QA 問種別の値と件数を含む。`exact` は全問共通の集計で、A1 完全一致と DB QA 正誤を使用する。`a1_subtype` は resolved の内訳。補助値として思考終端率、打ち切り率、構文失敗率、生成 token 長の平均を出す。思考終端は打ち切りの有無にかかわらずテキストの境界を調べる。

95% percentile 区間は seed 0 のクラスタ bootstrap 2,000回。A1 はクリップ、DB QA は `match_point_key` をクラスタとし、各タスクのクラスタを復元抽出して、選ばれたクラスタ内の問をすべて再集計する。該当する問・クラスタの件数を指標ごとに表示し、寄与クラスタが2未満では区間を `null` とする。DB QA の区間は11ポイントに依存し、問が独立だとした区間より広くなり得る。

子Cの `entropy.jsonl` は `(task, split, question_id, sample_index)` と `total`、`reasoning`、`answer` の `sum_nats`、`mean_nats`、`token_count` を持つ。`entropy_request.json` の `completions_sha256` と `entropy_version` を検証する。`event_vlm.rl_readiness.m2_vocab_entropy.v1` では、返却された stop token を含む全生成位置を集計し、思考部と回答部の件数の和を全体と照合する。token 数0の区間は平均への寄与なし。token entropy は全問の `diagnostics` と採点モードごとの `scores` に表示し、各モードの質問・クラスタで区間を算出する。sidecar が省略された run の token entropy は未測定。

## 実行と再開

生成、[token entropy](ENTROPY.md)、採点を1回で実行する。

```bash
.venv/bin/python -m src.tasks.event_vlm.rl_readiness run \
  --subset pilot --dataset "$A1_RELEASE" --inputs "$VAL_INPUTS" \
  --db-qa-jsonl "$DB_QA_VAL_JSONL" --db-qa-bundle "$DB_QA_VAL_BUNDLE" \
  --cache "$HF_CACHE" --output "$EVALUATION"
```

`generation/`、`entropy/`、`scored/` に順に成果物を保存する。別々のプロセスで実行するので、
entropy の開始前に vLLM が GPU メモリを解放する。vLLM が別環境なら `--generation-python`
にその仮想環境の Python を指定する。各工程のプロセス経過時間と終了値は
`pipeline_metrics.json` に保存する。`--checkpoint` と旧重み用の
`--expected-model-files-sha256` は生成・entropy の両方に適用する。

中断後は同じ引数と出力先で `run` を再実行する。確定済みの生成・entropy の行と採点結果を
照合し、欠けた部分を処理する。Drive を指定した場合は各工程の完了後に同期する。

### meiji-ia

[LSF の投入手順](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md#投入)に従い、
環境のビルド入力に合う完全 commit SHA を指定する。投入直前に `nvidia-smi` と
`bjobs -u all -q gpu` で空きを確認する。workload は #4335・#4336 が照合した
`/hpc_share/$USER/eval-3585` の val 資産と環境を参照する。

```bash
scripts=.agents/skills/tennis-meiji-ia/scripts/remote
workload=src/tasks/event_vlm/rl_readiness/meiji_ia.sh
bash "$scripts/submit.sh" --session "$session" --issue "$issue" --provider codex \
  --commit "$commit" --cpus 1 --mem 64G --gpu-wait 0s --wall-minutes "$minutes" \
  --outputs outputs/event_vlm/rl-readiness/"$experiment" \
  -- bash "$scripts/run_with_outputs.sh" bash "$workload" --subset pilot
```

混合 SFT は workload に
`--checkpoint "/hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/$epoch"` を渡す。
`ready.json` の `model_files_sha256` はベースとマージ済み重みを合わせた評価時の照合値で、
生成後の `generation/run_request.json` と比較できる。事前にディレクトリ単体を固定するときは、
[統合重みの照合手順](../evaluation/README.md#merged-checkpoints) で算出した値を
`--expected-model-files-sha256` に渡す。
中断したジョブの終端を確認し、[復旧手順](../../../../.agents/skills/tennis-meiji-ia/references/recovery.md)
に従って同じ commit・引数で `submit.sh` に `--resume-of "$previous_run_id"` を付ける。
workload は `bash "$workload" --restore "$previous_results" --subset pilot` の形で実行する。
`previous_results` に旧 run の `result-files/` を指定すると、工程途中の保存済み行も
再利用できる。サーバーの出力が失われた場合は、照合済みの工程が入った Drive の
rclone URI を指定する。

### RL 前後の 5120 tok 評価

GPU 投入前に、vLLM 0.34.0 の環境で固定 val 1,267問と pilot 112問のプロンプトを
CPU で展開する。各問で `prompt_tokens + 5120 <= 11920` を照合し、全問の ID・
トークン数・トークン列の SHA-256 を保存する。`over_budget` に該当する問の
ID とトークン数が入り、1問以上あればコマンドが終了値2を返す。

```bash
CUDA_VISIBLE_DEVICES="" python -m src.tasks.event_vlm.rl_readiness check-prompt-budget \
  --dataset "$A1_RELEASE" --inputs "$VAL_INPUTS" \
  --db-qa-jsonl "$DB_QA_VAL_JSONL" --db-qa-bundle "$DB_QA_VAL_BUNDLE" \
  --cache "$HF_CACHE" --checkpoint "$checkpoint" \
  --expected-model-files-sha256 "$checkpoint_sha256" --output "$prompt_budget_json"
```

上の LSF 投入コマンドの workload 引数を次のように指定する。`checkpoint` は統合済み
重みのディレクトリ、`checkpoint_sha256` は [統合重みの照合手順](../evaluation/README.md#merged-checkpoints)
で確認したディレクトリの digest。

```bash
bash "$scripts/run_with_outputs.sh" bash "$workload" \
  --subset pilot --seed 0 --question-batch-size 2 \
  --generation-profile event_vlm.rl_readiness.generation.v2 \
  --checkpoint "$checkpoint" --expected-model-files-sha256 "$checkpoint_sha256"
```

生成後に両 run の `generation/run_request.json` で `manifest_sha256`、
`question_ids_sha256`、`generation_profile_version`、`sampling`、`engine`、
`seed`、`samples_per_question`（64）、`question_batch_size`（2）を照合する。
同じ入力の全件評価は [A1 と DB QA の val 比較](../evaluation/README.md#rl-val-comparison-at-5120-tokens)
を参照する。

### 保存済み run の採点

[`evaluate_run`](evaluate.py) と CLI は生成時の manifest ファイル、A1 release、DB QA val JSONL を受け取る。生成 run の `manifest_sha256` から val manifest、A1 release manifest と val 例、DB QA val JSONL まで SHA-256 を照合し、生成時の subset から参照問を組み立てる。`source` とクラスタ ID は A1 が候補の出典とクリップ、DB QA が `db_qa` と `match_point_key` を使う。

```bash
.venv/bin/python -m src.tasks.event_vlm.rl_readiness score \
  --run-dir "$GENERATION" --manifest "$VAL_MANIFEST" \
  --a1-dataset "$A1_RELEASE" --db-qa-jsonl "$DB_QA_VAL_JSONL" \
  --output-dir "$SCORED"
```

entropy を結合する場合は `--entropy-dir` を渡す。版・入力 digest・各指標を `summary.json` に、問とサンプル番号に対応する正誤・正規化カテゴリ・失敗・報酬内訳を `scored_completions.jsonl` に保存する。同じ入力で再開するには `--resume` を渡す。

Greedy accuracy は決定的に1生成した正答率。#3696 や #4018 の旧 pass@16 / pass@8 は N と生成条件を記録して探索的比較に使う。#4018 のテキストのみの保存サンプルでは終了理由・打ち切り・生成 token 数・階層報酬による zero-var を評価できないため `null` とする。学習 rollout の N=8 は各ラウンドの訓練方策と入力順で観測した値であり、held-out val の尺度と併記する際には分割と方策を記す。有限ラベルでは大きな k で正答到達が飽和し得る。pass@64 とエントロピーは正答の安定性および報酬信号と併せて読む。
