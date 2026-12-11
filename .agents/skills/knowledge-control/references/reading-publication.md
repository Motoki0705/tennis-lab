# 読書ライブラリ登録の自動反映

論文・メモの登録依頼を受けたセッションは、リポジトリ内の作業ディレクトリから
`kg_publish_reading.py` を呼ぶ。引数は
[登録CLI](record.md#related-paper) の `add-paper`、`add-note`、`add-relation`、
`record-reading`、`record-adoption` と同じ。Git の `origin` と、同じ GitHub
リポジトリへ PR を作成・マージできる `gh` の認証を使う。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_publish_reading.py \
  add-paper "$PAPER_LOCATOR" --summary "$PAPER_SUMMARY"
```

## 1回の依頼に複数の操作がある場合

`--batch FILE` に登録操作の配列をJSONで渡す。`--batch -` は標準入力から同じ
JSONを読む。各操作はサブコマンドで始まる引数の配列。前の操作が返したIDを渡す
引数には `{"id_from": 1}`、関係の `--from` や `--to` に渡す
`paper:<id>`・`note:<id>` には `{"endpoint_from": 1}` を使う。
番号は操作の順序で、先頭を1とする。文字列の引数はそのまま登録CLIに渡す。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_publish_reading.py \
  --batch "$READING_REQUEST_JSON"
```

`READING_REQUEST_JSON` の例では、新規または既存の論文カードに読書記録を追記し、
そこにメモと関係を追加する。

```json
[
  ["add-paper", "<確認済みの論文URLまたは書誌ID>", "--preferred-slug", "<短名>", "--summary", "<AIが書いた要約>"],
  ["record-reading", {"id_from": 1}, "--status", "read", "--author", "user"],
  ["add-note", "--paper", {"id_from": 1}, "--author", "user", "--edited-by-ai", "--body", "<読書メモ>"],
  ["add-relation", "--from", {"endpoint_from": 3}, "--to", {"endpoint_from": 1},
   "--kind", "related", "--author", "ai", "--evidence", "<関係の根拠>"]
]
```

専用worktreeで順に全操作を実行し、変更全体を1コミット・1本のPRとして反映する。
途中で失敗した場合は、そのworktreeに変更を残して公開前に停止する。

## 限定マージ例外

この入口は `origin` の最新の `main` からメインcheckout配下の
`.claude/worktrees/` に専用のブランチとworktreeを作る。登録CLIが返した
`knowledge/reading_library/{papers,notes,relations}/<id>.md` の
追加または更新を、1リクエストにつき異なる20ファイルまで許可する。
作業差分、ステージした全差分、コミットの全差分を
確認し、削除、rename、symlink、実行可能ファイル、範囲外のパスを拒否する。
`kg_validate.py --check-summary --base-ref <main SHA>` で結果を検証する。

公開前に対象ファイルの全文と読み取った frontmatter に
[workerログと共通の公開検査](../../../ops/worker_logs/README.md#公開検査)を適用する。
標準の照合に加え、メールアドレス、秘密鍵、環境変数内の既知の秘密値、
認証トークンのパターンと、署名付きURLのクエリ（Azure SAS の `sig` など）を検査する。
違反がある場合は push 前に停止する。
コミットには読書ライブラリ用の固定名義を使う。

専用ブランチ `reading-library/<request_id>` の push と PR 作成は、
非公開のリクエスト記録で管理する。ローカルの記録に対応する PR 番号、作成時の
マーカー、リポジトリ、base・head ref、HEAD、ready 状態および GitHub の変更一覧が
一致した場合に限り、自動マージする。この例外は親Issueの担当や
`AGENT_AUTO_MERGE` に依存せず、実装・運用を変更するPRには
[通常のマージ条件](../../../ops/review/README.md)を適用する。

この入口を使う登録は、別cloneも含めて `origin` 上の `reading-library/lock`
ブランチで直列化する。検証後に、公開済みのmainと同じツリーの空コミットを
空のrefに対するlease付きでpushして確保する。後続は最大120秒待ち、確保した後で
`main` を取り直す。基点が進んでいれば登録からやり直し、合計3回で止める。
既存PRのブランチ更新とロックの解放には、照合したHEADを指定したleaseを使う。

マージは検証したPRのHEADを指定し、応答後に実際のマージcommitの親・差分と
`main` への反映を照合する。マージの応答を確認できない場合はロックを保持する。
JSONの `publication_lock_pending` が真なら、元のリクエストの `--retry` で
マージ結果とロックの解放を続ける。別の更新経路がマージ送信と競合した場合は、
実際のマージ親を照合して結果に返す。
[GitHubの同期マージAPI](https://docs.github.com/en/rest/pulls/pulls#merge-a-pull-request)

## 結果と再送

標準出力はJSON。終了値0の `merge_status` は `merged` または `unchanged`。
`pr` はPR番号、`merge_commit` は確認したマージcommit、`record_ids` は操作順の記録ID。
同じ記録を複数回操作した場合は最初の1件を返す。
新しい差分がなければ `unchanged` を返す。

失敗時は終了値2と `stage`、`error`、操作中なら1から数えた `operation`、
残っている `worktree`、非公開の
`request_file`、再送用引数 `retry` を返す。コマンドの診断がある場合は、
同じディレクトリの `failure.json` で確認できる。`merge_status: unconfirmed` の
再送は、マージを送る前に既存PRの結果を確認する。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_publish_reading.py \
  --retry "$REQUEST_ID"
```

再送では保存した操作列、メモ・関係のID、作成済みのPRを再利用する。呼び出し側が
コマンドの開始前に再送先を確保する場合は、初回に `--request-id <32桁の小文字16進数>`
を渡す。内容を直して登録し直す場合は、公開前に停止したことを結果で確認してから
新しいリクエストとして呼ぶ。

## 停止と再開

停止ファイルはGitの共通ディレクトリに置く。実行中の登録も push、PR作成、マージの
送信前に検査する。送信済みのマージは再送時の結果照合で確認する。

```bash
reading_git_dir="$(git rev-parse --path-format=absolute --git-common-dir)"
touch "$reading_git_dir/reading-library-publication.disabled"
```

再開は `rm "$reading_git_dir/reading-library-publication.disabled"` を実行し、
止まったリクエストを `--retry` で続ける。
