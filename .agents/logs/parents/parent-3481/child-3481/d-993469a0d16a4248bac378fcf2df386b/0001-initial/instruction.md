# #3481 親運用フィードバック集約の実装（1 PR）

親issue #3481 の本文（特に「全体方針・合意事項」1〜6と「全体の完了条件」）が合意済みの要件。ac-6（実運用1周期の確認）は親がマージ後に行うので、このPRでは ac-1〜ac-5 を満たす。
既存の非作業コンテナ（証拠用issue `parent-evidence`、改善提案 `issue:proposal`）と改善提案の日次期限処理 `improvement-expire`（timer `proposal-expiry`）の作りを踏襲する。下の設計は親の決定。実装上の理由で変える必要があれば、理由をPRと最終報告に書く（合意の範囲を超える変更は needs_parent）。

## 1. 集約issue（コンテナ）

- ラベル `parent-feedback` だけを付ける（issue:parent/child/standalone/proposal、enhancement、GPU負荷ラベルは付けない）。本文1行目に固定マーカー `<!-- parent-feedback:v1 {"period_start":"…","period_end":"…"} -->`（ISO8601, +09:00）。
- 期間: 起点 2026-12-04T00:00:00+09:00 から3日ごとの固定窓 [start, start+3d)。期間はマーカーで一意に決まり、同じ期間の集約issueは状態を問わず1件まで（重複は検出してエラー）。
- タイトル例: `[親運用フィードバック] 2026-12-04〜2026-12-06`（終了日は含む日の表示）。
- 本文: 目的と使い方の短い説明（追記はCLIからだけ行う旨と、skill参照）、および項目一覧の自動更新節（項目ID・要約・領域・共感した親の数・観測した親の番号・取り組み先の親issue）。本文の一覧はコメントからの決定的な射影で、書込みのたびに再生成する（並行書込みで古くなっても次の書込みで回復する）。
- 非作業issueとして除外する: `issues/evidence.py` に `is_feedback_issue`（ラベルまたはマーカー）を加え、`require_work_issue`、dispatcherの `is_container`、opsreport の shell・organization の除外、`issues` CLI の役割ラベル拒否、consistency（proposal と同様に役割ラベル・親子関係との衝突を問題にする）に組み込む。他に作業候補を列挙する箇所があれば同様に除外する。

## 2. 周期の生成と強制close（timer）

- `tl parent --repo Motoki0705/tennis-lab feedback-rotate [--now ISO] [--dry-run]`（--parent 不要、improvement-expire と同じ形）。
  1. period_end <= now の open な集約issueを、未処理項目の有無にかかわらず close（state_reason completed）。close前に本文の一覧を最終更新し、終了コメントを1件残す（マーカー付きで冪等）。
  2. 現在の期間の集約issueがなければ作る。作成は `issues.creation.create_issue_once` とreceiptで、曖昧な結果を再送しない。現在期間の集約issueがclose済みで存在する場合は作り直さず、その旨を返す。
  3. 期間の繰越し・未処理項目の移動・自動起票はしない。
- 結果はJSON（closed/created/skipped）。
- systemd: `.agents/ops/parent/systemd/` に `tennis-lab-parent-feedback.{service,timer}`（hourly、Persistent=true）。`ops_control/targets.py` に `parent-feedback` の timer_target を追加（agentsには含めない）。ops_control README の対象表に1行。
- 親の追記時（下記 add/empathize）に現在期間の集約issueがない場合も、同じ生成処理を同じロック下で呼んでよい（timerの遅延で親が止まらないように）。生成と close の判定は1関数にまとめる。

## 3. 親のCLI（`tl parent --parent N feedback …`）

項目・共感・取り組み済みは、集約issueへの構造化コメント（マーカー + 人間向け本文）で表す。GitHubの投稿者は全親で同じなので、観測した親は**マーカーの親issue番号**で識別する。書込み操作は、セッションが `--parent N` の active な担当であることを要求する（手動・自律の両方）。ロックは改善提案と同様のrepo単位ロックを使う。

- `feedback periods`: 集約issueの一覧（番号・期間・open/closed・項目数）。
- `feedback list [--issue M]`: 既定は現在期間のopenな集約issue。項目を共感数（異なる親の数）の多い順に、要約・領域・根拠URL・観測した親・取り組み状態つきで返す。応答に `snapshot`（その時点の最新の項目・共感の識別子）を含める。
- `feedback add --snapshot S --spec -`: 現在期間の集約issueに項目を追加。spec は `summary`（1行）、`area`（skill / parent-cli / board / dispatcher / workers / review / memory / other）、`observation`、`evidence`（URL・PR・ログの参照、1件以上必須）、`impact`、任意の `proposal`。`--snapshot` が最新でなければ（list以降に項目が増えた）拒否し、list の再確認を求める（追記前の照合を強制する）。
- `feedback empathize --issue M --item ID --spec -`: 既存項目への共感。spec は `evidence`（必須）と `note`。同じ親の2回目の共感と、自分が作った項目への共感は拒否する（既存コメントURLを返す）。射影側でも親番号で重複を除くので、手書き・競合で重複しても1件と数える。現在期間のopenな集約issueに限る。
- `feedback take --issue M --items ID[,ID…]`: 取り組み用skillで、`--parent` の新しい親issue（issue:parent、セッションが担当）へまとめた項目に印を付ける。open/closeどちらの集約issueにも書ける。集約issueをcloseしない。同じ項目を別の親が再度 take する場合は拒否せず両方を記録し、list で全取り組み先を示す。
- 項目IDは項目コメントのGitHubコメントID。projection（コメント列→項目・共感数・取り組み先）は I/O なしの純関数にしてテストする。マーカーの不正・参照先不明の共感は黙って捨てず、list の `problems` に出す。
- `cli_help.py` のhelp・使用例、`.agents/ops/parent/README.md` に節を追加（ドキュメントは二重管理しない）。

## 4. parent-session skill

- `SKILL.md` の場面表に1行（親の運用で改善点に気付いた → 新しい参照ファイル `references/feedback.md`）。
- `references/feedback.md`: 書く場面（気付いた時点で、作業中・終了時を問わない）、対象（親が運用中に触れるAI運用全体）、手順（list → 同じ問題なら empathize、なければ add）、即時に作業を止めているバグは従来どおり別issue、という範囲。
- `references/finish.md` の「次回改善」に使い分けを1文: 親の運用に関する改善点は集約issueへ、`improvement` は担当タスクの成果に関する改善だけ。

## 5. 取り組み用skill

- 新しいskill `.agents/skills/parent-feedback/SKILL.md`（既存skillと同じfrontmatter形式・日本語）。人間が親AIを起動して使う。
  1. `feedback periods` / `feedback list --issue M` で対象の集約issue（open/closeどちらでも）を選び、未取り組みの項目を共感数の多い順に人間へ示す（取り組み済みは区別して示す）。
  2. 人間が選んだ項目を、出典（集約issueと項目コメントURL、共感した親）付きで新しい親issue1件にまとめる（既存の親issue書式と `tl issues render` 等の起票手段に従う）。
  3. その親で parent-session の通常の流れ（担当登録 → 合意 → 分割 → 実装）に入り、`feedback take` で印を付ける。
  4. 集約issueはcloseしない（closeはtimerだけ）。同じ集約issueに複数回起動してよく、毎回別の親issueを作る。
- skill一覧の記載箇所（.agents/README.md 等）があれば追加する。

## テストと検証

- 純関数: 期間計算（境界・タイムゾーン）、projection（共感数の重複除外、自己共感、取り組み先複数、不正マーカー）、snapshot照合。
- rotate: fake GH で、期限切れclose・現在期間の作成・再実行の冪等・close済み現在期間の非再作成・重複検出。
- 除外: 集約issueが dispatcher・opsreport・require_work_issue・consistency で作業issueとして扱われないこと。
- CLI: 担当でないセッションの書込み拒否、古いsnapshotの拒否、同じ親の重複共感の拒否、take の closed issue への書込み。
- `tests/unit/agents_ops` の既存の構成・fakeを再利用する。pre-commit と prepush を通して ready PR を作り、`Refs #3481`（closingは書かない。ac-6が残るため）。
- 実GitHubへの書込み（集約issueの作成・timer導入）はしない。`feedback-rotate --dry-run` の実行結果だけはPRに載せてよい。
