# 親 #4327 からの補足（Issue にない文脈）

## 子の対応表
子A = #4334（採点・集計層と GPU なし再解析）、子B = #4335（RL 条件の生成器）、子C = #4336（全語彙 token entropy）。
3つは並列に委任している。共有する「生の completion 記録の契約」は各子の本文と同じ。`rl_readiness/` 配下は子ごとに別モジュールを持ち、CLI の入口などで衝突した場合は後からマージする側が取り込む。

## meiji-ia 上の既存資源（親が 2026-12-11 に読み取りで確認）
- 作業ルートは `[local path]`。ログインシェルは tcsh なので、`ssh meiji-ia bash -s < script.sh` などで bash を明示する。公開記録にはユーザー名を書かず `$USER` とする。
- マージ済み重み：混合 SFT `preparation/mixed-3696/merged/epoch-01|02|03`、Run A/B `preparation/grpo-4018/merged/runA_ep01|runB_ep01`。未学習 M2 は HF キャッシュの固定 snapshot。
- A1 val：`data/val/event-vlm-sft-v1`（manifest SHA-256 `e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db`）。
- DB QA val：`inputs/mixed-3696/db_qa_dataset/val.jsonl`（419行、SHA-256 `65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543`、11ポイント・12問種、カメラ数 2/3/4 = 140/144/135）、bundle `inputs/mixed-3696/db_qa_val_bundle`（manifest SHA-256 `37ded341706cb01cc00e0696ac8c30099d9f7a6a88e3460661f7fc202c1bea5c`）。
- #4018 の学習 rollout：`runs/m2-thinking-grpo-4018/{runA_sft_ep01,runB_untrained}[local path],rollouts.jsonl,rollout_stats.json}`（各20ラウンド、1ラウンド最大256プロンプト × G=8）と `updates.jsonl`（632行、ppo_epoch 1/2 の両方を含む）。
- #4018 の val 評価出力：`runs/m2-thinking-grpo-4018/eval-ep01-v2/`（`a1_val_thinking_greedy|pass8|pass16`、`db_qa_val_thinking`、`a1_val_nothinking`）。pass 系は旧 `pass_at_k` の `samples.jsonl`（テキストのみ、token ID・終了理由なし）と `summary.json`。思考ありの旧 pass-at-k は文法制約を使っておらず、RL rollout と同じく制約なし。
- 実測の参考：RL rollout の1ラウンド目（ほぼ打ち切りの長い出力）は 2,048 completion・約1.8〜2.1M トークンを約670〜700秒で生成（約2.7〜3.0k tok/s、32プロンプト×8のチャンク同期）。

## 注意
- GPU は LSF 排他（tennis-meiji-ia skill）。投入前に `nvidia-smi` と `bjobs -u all -q gpu` を確認する。各子の GPU 使用は本文の上限（smoke 30分未満）に従い、超える場合は親へ返す。
- test split は参照しない。
