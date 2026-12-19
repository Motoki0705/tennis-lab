# #4453 の続き：既存 PR #4767 の仕上げ

## 現在の状態（親が確認済み）

- 評価の実行は完了しています。GPU ジョブを追加で流す必要はありません。
  - CPU LSF 4600: 重みの digest 照合とプロンプト長の検査。digest `6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f` が、学習 run の複製と評価用の配置先で一致しました。
  - GPU LSF 4612〜4616: A1 Greedy、DB QA Greedy、A1 n=8、DB QA n=8、pilot v2。commit 6138841b で実行し、5件とも exit 0 でした。
  - 出力の保存先:
    - Drive `outputs/event_vlm/eval/rl-post-4453/`
    - Drive `outputs/event_vlm/rl-readiness/pilot-rl-post-4453-v2/20261219T091111Z-1718`
    - 運用記録 `operations/meiji-ia/rl-post-4453/<run_id>`
- 前後比較と knowledge 記録は、PR #4767 にまとまっています。
  - ブランチ `claude/parent-4447-issue-4453-eval-post`、HEAD `0f0d06748eb10fca8f8649eca0d6fab4ca40720c`。
  - PR は draft を解除してあり、未マージです。
  - この PR は Claude のサブエージェントが作りました。ユーザーの指示でその作業を止め、続きを Codex ワーカーに任せます。
- 作業場所:
  - worktree は `.claude/worktrees/parent-4447-issue-4453` です。
  - ワーカー用のブランチ名に合わせ、ローカルのブランチを `codex/parent-4447-issue-4453-eval-post` に付け替えました。HEAD は同じ `0f0d067` です。
  - このブランチに push し、PR #4767 の内容と下記の修正を含む新しい PR を作ってください。
  - PR #4767 は、新しい PR ができたあとに親が閉じます。
- 親が Drive の summary.json と照合した値:
  - A1 Greedy: kind 80.39%、subtype 65.56%、完全一致 63.09%
  - DB QA Greedy: 52.98%
  - PR の差分に個人のユーザー名はなく、test split も使っていません。

## 残っている作業

### 1. 集約ノード 000072 に「RL 前の指標は RL の結果を予測できたか」の節を加える

Issue の目的と2つ目の受入条件にある問いです。現在の記録にはまだありません。

RL 前の readiness 指標（#4452、ノード 000065）が示していたことと、実際の RL の結果を指標ごとに突き合わせてください。少なくとも次を含めます。

- RL 前の pass@64 91.96% と Cover の値は、RL による pass@1 の伸びを示していたか、または上限になっていたか。RL 後の pass@1 は 59.38% で、RL 前の pass@64 には届いていません。
- RL 前の zero-variance 13.73% と、#4451 の学習初期ラウンドで実際に出た zero-variance の比較。
  - R1 の値はノード 000066 と Drive `operations/meiji-ia/grpo-4451/20261214T115528Z-64f7` の round_metrics.jsonl にあります。
  - ローカルの写しは `[local path]` です。
- RL 前の打ち切り率 23.41% と出力長を、学習 R1 の打ち切り率と出力長と比べる。
- A1 と DB QA の readiness の違いと、タスクごとの改善幅の対応。

RL 1回の結果で言えることと言えないことを明記してください。言えるのは、各予測が当たったかどうかです。複数の run にわたる予測の妥当性は推定できません。

同じ節に、出力上限を広げた効果を1〜2行で書いてください。根拠は #4018 Run A との比較を使い、交絡を明記してください。Run A は epoch-01 起点・1024 tok、今回は epoch-03 起点・5120 tok で、起点も上限も違います。

数値は既存のノードと Drive の学習記録にあるものを使い、短くまとめてください。

### 2. 新しい PR の本文を記録専用 PR の形式に合わせる

PR #4767 の本文を元にしてください。

`.agents/ops/review/README.md` の「記録専用PRの実行証拠」に従います。

- `## 実行証拠` の節を作り、中身を `json` のコードブロック1つにします。
- キーは次のとおりです。
  - `head_sha`: push 後の完全な HEAD
  - `status`: `"passed"`
  - `command`: 前後比較の解析スクリプトを再現するコマンド
  - `exit_code`: その終了値
  - `result`: 再現できた内容を1行で
- 解析スクリプト（`knowledge/runs/group-i4453-m2-ep03-rl-post-5120/paired_*.py`）は、新しい HEAD で実行し直してください。
- 補足は別の節に書きます。
- `Refs #4453` を `Closes #4453` に変えます。`親 #4447` は残します。

### 3. 検証して push する

- `kg_validate.py --check-summary --base-ref origin/main` と `python -m scripts.ci_metrics.prepush` を通してから push してください。
- マージはしないでください。

## 制約

- 追加の GPU ジョブ、評価条件の変更、test split の参照はしません。
- 公開する記録には、meiji-ia の個人のユーザー名や他の利用者の ID を書きません。`$USER` と記します。
- 共有 `.venv` は変更しません。
  - 共有 `.venv` には、lockfile にある sqlalchemy・pypdf・protego・pyarrow・mwparserfromhell が入っていません。prepush でこれらが必要なら、共有 venv の外で一時的に補ってください。前任者は `[local path]` を PYTHONPATH に足して通しました。
  - 共有 venv を同期するかどうかは、ユーザーがまだ決めていません。
- meiji-ia に SSH が必要な場合は、tennis-meiji-ia skill の VPN 手順に従ってください。
  - いまは接続済みで、別の作業も同じ接続を使っています。
  - `vpn disconnect` はしないでください。
