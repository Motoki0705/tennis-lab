# tl lead

1つのセッション（リード）が1つのIssueを担当し、ワーカーの成果を自分で統合して、統合した版を1回レビューしてからマージするための薄いCLI。進め方と判断の基準は [lead-session skill](../../skills/lead-session/SKILL.md) にある。ここにはCLIの仕様と設計上の判断だけを書く。

## コマンド

すべて1つのJSONを標準出力に出す。拒否は終了値2で、`reason`（何が）・`detail`（なぜ）・`next`（次の一手）を返す。`worker`・`review`・`gate`・`merge` は、作業する worktree の中で実行する（repo、ワーカーの分岐元、レビューの対象をそこから決める）。

| コマンド | すること | 実装 |
|---|---|---|
| `start <N> [--summary S]` | openなIssueを担当する。ラベル・本文の形式は問わない | [assignment.py](assignment.py) |
| `status <N>` | 手元の記録を読む（開始時刻、最初の実物までの時間、ワーカー、最新のレビュー） | 同上 |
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
- **担当の記録は既存の registry を使う。** `start`/`handoff`/`finish` は `tl parent register`/`handoff`/`release` へ転送する。掲示板と担当表示がこの registry（担当の名簿）を読むので、両者を変えずに使える。転送先が一部だけ反映して失敗したときは、終了値ではなく registry の現在の一覧から、担当が成立したかを決める。

### 分かっている限界

- マージ条件の根拠は手元の `review.json` である。リードが記録を書き換えないことを前提にしており、PR上のコメントとの照合はしていない。
- PRに載せるレビューの本文は、checkout配下のパスをrepo相対に直し、ほかの手元のパスと秘匿値を伏せる。認証情報・セッション識別子・安全でないURLを含む本文は載せず、判定と件数だけをコメントする（`comment: reduced`）。コメントの投稿に失敗した場合（`comment: failed`）も、マージ条件は満たされる。そのときPR上にはレビューの記録が残らない。
- レビューとマージ判定はGitHubが示すマージ先とHEADの共通祖先を照合する。コミットが手元にない場合は fetch して再実行する。マージ時は本文、PRタイトル、コミット、GitHubの閉鎖対象を確認する。
- リードの異常終了後もワーカーやレビューが残る場合がある。再開前に [復旧手順](../../skills/lead-session/references/recovery.md) で稼働状況と結果を確認する。

## 旧方式の段階撤去

1. 新しいIssueは研究を含めてリードが引き受ける。既存の親の子・委任・予約・PRは従来の経路で完了させ、進行中に方式を切り替えない。旧dispatcherは既存予約の復帰に限り、新しい案件の入口には使わない。
2. 旧方式の担当、引継ぎ待ち、実行中のジョブ・レビュー、未処理の結果がなくなった時点で、登録・名簿・掲示板・Herdr表示を共通機能として切り出し、既存記録の読取と引継ぎを検証する。
3. 共通機能の切り出し後に、旧委任・受領・自動進行、旧方式専用の手順・テストを撤去する。ログの公開方針、保存済み記録・ラベル・名簿の一括整理は別途判断する。

`merge` は自動マージ権限があるとき、名簿の `assignments` で現セッションに対象リポジトリ・Issueの有効な担当が1件あることを確認する。最終確認から送信までは担当変更をロックする。`gate` はPRとレビューの適合性を読み取るだけで、担当権限は付与しない。

### 現行の親CLIとの関係

`tl parent` の委任・受領・レビュー進行・受入（`create-child`、`delegate`、`receive-worker`、`verify-result`、`review-request`、`merge-*`、`release --ended`）は使わない。使うのは担当の記録（`register`、`summary`、`handoff`、`release --note-file`）と、掲示板・表示だけである。

`start` は現行の `register` を通るので、その副作用が残る。担当の記録を GitHub の別のIssue（証拠用Issue）に書くことと、判断の記録を main へのPRとして公開しようとすることである。

## テスト

| ファイル | 層 | 確かめること |
|---|---|---|
| `tests/e2e/agents_ops/test_lead_assignment.py` | e2e | 任意のIssueの担当・終了・引継ぎ、拒否の伝わり方、最初の実物までの時間 |
| `tests/unit/agents_ops/test_lead_registry_answers.py` | unit | 転送先が一部だけ反映して失敗したときの判定 |
| `tests/e2e/agents_ops/test_lead_workers.py` | e2e | ワーカーの起動・継続・model×effortの受け渡し・失敗の見え方 |
| `tests/unit/agents_ops/test_lead_gate.py` | unit | マージ条件の計算 |
| `tests/e2e/agents_ops/test_lead_review.py` | e2e | レビュー→gate→マージ、HEADが動いたときの再レビュー |
