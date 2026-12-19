# tl lead

1つのセッション（リード）が1つのIssueを担当し、ワーカーの成果を自分で統合して、統合した版を1回レビューしてからマージするための薄いCLI。進め方と判断の基準は [lead-session skill](../../skills/lead-session/SKILL.md) にある。ここにはCLIの仕様と設計上の判断だけを書く。

## コマンド

すべて1つのJSONを標準出力に出す。拒否は終了値2で、`reason`（何が）・`detail`（なぜ）・`next`（次の一手）を返す。`worker`・`review`・`gate`・`merge` は、作業する worktree の中で実行する（repo、ワーカーの分岐元、レビューの対象をそこから決める）。

| コマンド | すること | 実装 |
|---|---|---|
| `start <N> [--summary S]` | openなIssueを担当する。ラベル・本文の形式は問わない | [assignment.py](assignment.py) |
| `assignments` / `status <N>` | 現セッションの担当一覧／指定Issueの担当と手元の記録を読む（開始時刻、最初の実物までの時間、ワーカー、最新のレビュー） | 同上 |
| `shown <N> --what T [--url U]` | 人間に実物を見せたことを記録する | 同上 |
| `summary <N> --text S` / `handoff <N> ...` / `finish <N> --note-file F` | 一覧の要約の更新、引継ぎ、担当の終了 | 同上 |
| `board ...` / `display ...` | 掲示板（担当中のAIどうし・人間との連絡）と担当表示（端末の一覧に出る担当名。Herdr）のCLIへ、`--help` も含めて引数をそのまま渡す | 同上 |
| `worker start\|send\|result\|stop\|list` | Codexワーカーを共通ランナーで動かす。`start`/`send` は終了まで待つ | [workers.py](workers.py) |
| `review --issue N --pr P [--response-file F]` | PRの現在のHEADを reviewer（[agents.conf](../lib/agents.conf) の `REVIEW_AGENT`）に読ませ、結果を記録してPRへコメントする。2回目以降は前回の指摘と `--response-file` の回答を渡す。同じIssueのレビューは同時に1つ | [review.py](review.py) |
| `gate --issue N --pr P` / `merge --issue N --pr P` | マージ条件を今の事実から計算する／満たせばマージする | [gate.py](gate.py) |

## 手元の記録

`${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/lead/<owner>__<repo>/issue-<N>/` に置く。Git作業ツリー内には保存しない。リポジトリ名は小文字で統一し、既存の表記が1つならそのまま使う。大文字小文字だけが違う記録が複数あれば処理を止める。共有する記録はIssueとPRである。

```
lead.json                     開始・終了の時刻、見せた実物の一覧（version 1）
workers/<名前>/worker.json    ワーカーの場所・branch・ターン一覧
workers/<名前>/turn-NNN/      共通ランナーの run dir（依頼文、最終報告、実効 model/effort）
reviews/<NNN>/review.json     レビュー1回分（対象HEAD、verdict、指摘）
reviews/<NNN>/run/            reviewer の run dir
```

JSONは版付きで、壊れたファイルや未知の版を空の状態に置き換えない（読めなければ拒否する）。

## 設計上の判断

- **進行状態を持たない。** マージしてよいかは、PRの現在のHEAD・そのHEADに対する最新のレビュー・`needs-human` ラベル・`AGENT_AUTO_MERGE` から毎回計算する。状態機械が無いので、状態を直すための復旧コマンドも無い。
- **レビューはHEADとマージ先に結び付く。** どちらかが変わったら再レビューする。
- **pushするのはリードだけ。** ワーカーは自分の worktree と branch に書き、リードが取り込む。レビュー対象のHEADが他者の push で動くことが構造上ない。
- **レビュー用の worktree を作らない。** reviewer はリードの worktree を読み取り専用で読む。HEADの一致と、未コミットの変更・未追跡のファイルがないことを、起動前と終了後に確かめる。全ファイルの展開（約8万ファイル）に伴う失敗が起きない。
- **レビューはIssueとPRの組に結び付く。** PR本文の参照と過去のレビュー記録を照合する。マージ前にGitHubの閉鎖対象と本文の一致も確かめ、担当外のIssueを閉じるPRを止める。途中のPRは `Refs` で参照する。
- **指摘を自分で無効にできない。** 通るのは「現在のHEADに対する最新レビューが指摘なし」のときだけ。不同意は理由を添えて再レビューし、reviewer か人間が決める。
- **担当の正本はローカルの名簿**。マージ権限があるときも、名簿上の現セッションの担当が active の場合だけマージする。最終照合から送信まで担当変更をロックする。

### 分かっている限界

- マージ条件の根拠は手元の `review.json` である。リードが記録を書き換えないことを前提にしており、PR上のコメントとの照合はしていない。
- PRに載せるレビューの本文は、checkout配下のパスをrepo相対に直し、ほかの手元のパスと秘匿値を伏せる。認証情報・セッション識別子・安全でないURLを含む本文は載せず、判定と件数だけをコメントする（`comment: reduced`）。コメントの投稿に失敗した場合（`comment: failed`）も、マージ条件は満たされる。そのときPR上にはレビューの記録が残らない。
- レビューとマージ判定はGitHubが示すマージ先とHEADの共通祖先を照合する。コミットが手元にない場合は fetch して再実行する。マージ時は本文、PRタイトル、コミット、GitHubの閉鎖対象を確認する。
- リードの異常終了後もワーカーやレビューが残る場合がある。再開前に [復旧手順](../../skills/lead-session/references/recovery.md) で稼働状況と結果を確認する。

## 担当と引継ぎ

[名簿](../registry/ownership.py) は `$XDG_STATE_HOME/tennis-lab-agents/parent-sessions/`（既定の基点は `~/.local/state`）をそのまま使う。v1 の一体型と v2 の分割型を読み書きし、既存の担当世代、要約、掲示板の名前と未読を引き継ぐ。担当操作は手元の名簿にメモを残す。Issueへの投稿やログ公開は行わない。引継ぎ内容の共有は [公開手順](../../skills/lead-session/references/publish.md) に従う。

| 操作 | 名簿の変化 |
|---|---|
| `start N --summary S` | openなIssueを担当。同じ会話での再実行は世代と開始時刻を維持する。要約はセッション共通で更新には `summary N --text S` を使う |
| `handoff N --note-file F` | `handoff_pending` にする。担当の権限はここで止まる |
| `handoff N --accept --summary S --note-file F` | 引継ぎ待ち、解除済み、終了済みの担当を次の世代で引き受ける |
| `finish N --note-file F` | `released` にする。IssueやPRは別に確認する |

## 切替と再開

1. 導入前に旧世代の予約、実行中のジョブ・レビュー、未回収の成果・公開待ちを担当者と照合する。実行を中断せず、未処理分の回収と保全を済ませてから切り替える。未終了の旧実行・予約が名簿に残る場合、候補の検査が `state_incompatible` で止まる。旧世代で終了を照合してから `tl-runtime update --recheck` を使う。旧自動進行の再開や再投入は行わない。掲示板Webを運用中なら世代切替前に [新しいunit](../board/systemd/tennis-lab-board-web.service) の起動行（`tl lead board web`）を反映し、user managerに定義を再読込させる。廃止したunitは [運用手順](../ops_control/README.md#撤去済みunit) を確認する。ログ・名簿・バックアップの削除、再登録、ラベル一括変更は不要。
2. [世代の更新](../native/README.md) 後は `tl lead assignments`、`tl lead status N`、`tl lead board whoami` で照合する。担当中のリードはそのまま続けられる。以前の担当に `lead.json` がない場合は同じ会話で `start` すると名簿の世代を保って作業記録を開始できる。閉じたIssueでも `finish` は可能。
3. 会話が変わったら引継ぎを受領する。前任が中断しているときだけ、停止と成果を確認し `--accept --recover` を使う。未終了の旧実行が記録されている場合は引取りを拒否する。過去の成果は差分と実行記録で確認し、統合版をレビューする。既存のリードのワーカーは [復旧手順](../../skills/lead-session/references/recovery.md) で再開する。

`applied_with_problems`（終了値1）は名簿更新後に作業記録の保存や同期に失敗したことを示す。同じ内容のメモで引継ぎ・終了を再試行しても同じ担当世代のメモは重複しない。表示だけなら `tl lead display sync`、要約なら `tl lead summary N --text S` を使う。担当の照合には `assignments` と `status N` を使う。
