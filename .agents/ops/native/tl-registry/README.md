# 親 registry の契約

読み取り view または排他 transaction ごとに、その実行世代の `tl-registry` を一つ起動する。UTF-8 の JSON Lines で、標準入力の各要求に対して標準出力へ応答を一行返す。状態は子プロセスの寿命内に限る。同じ transaction の GitHub I/O が続く間は、子プロセスと解析済み索引を再利用する。Python の入口は `runtime.context.native_binary("tl-registry")` で解決する。

要求は `op` を持つ JSON object。応答は `{"result": …}` または `{"error": {"reason": …, "path": …, "detail": …}}`。エラーの path は state root からの相対名。ファイル検査のエラーは `entry`、`location`、該当する場合は `errno` を持つ。計測時は `--metrics` を渡し、応答の `reads` に読んだファイルの相対名・バイト数・壁時計秒の配列を返す。

| op | 入力 | result |
|---|---|---|
| `load` | 継承した `--root-fd` と書込み時の `--lock-fd`、構造の読取りには `validate: false` | `version`、索引の `exists`、casefold したキーごとの `owners`。構造の読取りでは元の `keys` |
| `get` | `key`、必要なら `casefold: true` | 固定した記録、欠落なら `null`。casefold 後の複数一致はエラー |
| `observe` | `load` 済みの検証付き読み取り view | 最新の `view` と、内容が変化したキーの `changed`。この応答の view が後続の `get` の基準になる |
| `worker_tasks`、`review_refs` | `keys` | worker の参照または進行の照合に使うフィールドと、指定した全記録の実行根拠 |
| `suspend`、`refresh` | `refresh` は対象の `focus`。全体の場合は `null` | `suspend` は `null`。 `refresh` は反映候補の別親のキー配列、変更がなければ `null` |
| `accept` | 反映候補のキーに対応するローカル編集 `local`、その他の所有者編集 `owners` | 照合後の `load` と同じ形式 |
| `compare` | 以前の JSON を含む文字列 `expected_json`、現在の `live` | 一致の真偽値 |
| `prepare`、`publish` | `prepare` は親の `updates`、`migrate`、`expiry` | `prepare` は `null`。 `publish` は保存後の `load` と同じ形式 |
| `recover_expiry` | 書込みロック内で `load` の前に呼ぶ | `null` |

`local`、`owners`、`updates` はキーから値への対応で、値の `null` は削除を示す。`accept` の `owners` は索引の3項目に、編集中の親記録にあれば `owner_mode` と `assignment_binding` を加える。通常の終了は標準入力を閉じて子を回収する。準備済みの一時ファイルは子の終了時に片付ける。欠落した実行ファイルは `native_binary_unavailable` で失敗する。

## 永続形式とエラー

- `registry.json` は `version` と `parents` を持つ。v1 の `parents` は記録本体、v2 は `session`、`status`、`generation` の所有者索引。v2 本体は `parents/<digest>.json`。digest は索引の元のキーを UTF-8 の JSON 文字列として符号化した SHA-256。操作上のキーは casefold し、エイリアスの衝突を拒否する。同じセッションの `active` / `handoff_pending` が複数ある場合、該当記録の `owner_mode` がすべて `manual` で、各 `assignment_binding` が現在の所有者索引3項目と一致する場合に限り受理する。v2 はこの検査で重複する記録の本体だけを読む。
- 状態が未作成なら空の v1 として扱う。移行は明示操作で行い、v1 の記録を `registry-v1.backup.json` に残す。既存の backup が移行対象と異なる場合は拒否する。旧世代も引き続き読み書きできる。
- JSON 文法、UTF-8、入れ子を含む重複キーは `registry_json`。形式と型、所有者の重複は `registry_format`。索引にある本体の欠落は `registry_record_missing`。本体と索引の所有者情報の不一致は `registry_mismatch`。v2 本体の内容は取得時に検査する。候補世代の状態検査では全記録を取得する。タスクの権限やレビュー設定の業務契約は Python の既存の検査を使う。
- 旧 `read_data` 相当の構造の読取りは、v1 の部分レコードと元のキーを保持する。v2 の索引形式と索引・本体の所有者照合は適用する。snapshot と排他操作は所有者と業務データを検査し、v1 では取得時に全記録を検査する。
- `worker_tasks` と `review_refs` は、未知のレビュー版や欠けた `request` を `registry_format` で拒否する。版1〜4の実行根拠を返し、Python は各記録のタスク権限、レビューの権限・設定・run ID を全件取得と同じ規則で検証してから結果を使う。

## ロック、再検証、保存

Python が `registry.lock` と従来の外側のロックを取得する。Python の `StateDirectory` がディレクトリを検査し、開いた FD を渡す。子はその FD に相対の操作を行い、索引・本体・一時ファイルを所有者、リンク数、モード、ファイル種別で検査する。ディレクトリとロックの名前が指す inode は要求時と保存前に照合する。読み取り snapshot は v2 本体の FD を固定する。共有ロックを使う snapshot は通常、取得後すぐにロックを解放する。

`observe` は読み取り snapshot を更新する。v2 では指紋が変わった本体を読み、変化した行のキーを返す。削除したキーも `changed` に含む。更新の照合には既存の読み取り snapshot と同じ所有者索引・ジャーナルの検査を使う。

掲示板は SQLite の短い処理中も共有ロックを保持し、参照した担当が変わらないようにする。registry には書き込まないため、未完了の expiry journal がある間も配送結果を SQLite に保存できる。

指紋は device、inode、サイズ、mtime と ctime の秒とナノ秒を含む。ロックを再取得したときは、指紋が変わった索引と本体だけを読み直す。通常の書き手は一時ファイルからの rename で公開し、本体の旧 FD を使って変更前後の JSON を比較できる。同内容の原子的な差し替えは再検証を通る。その場での書換えを示す指紋の変化は、変更前の内容を復元できなくても変更として扱う。I/O 前に既に永続状態が変わっていれば操作を止める。

フォーカスした親と version の変更は競合になる。全体に依存する操作は、いずれかの変更で競合になる。別の親だけが変わった場合は、その親にローカル編集がなく、反映後の担当集合が上記の役割の検査を通れば取り込む。フォーカスした親の未保存編集と参照は保持する。

ロック内で v2 の変更した本体と必要な索引を準備する。同じディレクトリの排他的に作成した一時ファイルに書き、fsync の後に本体、索引の順で rename する。索引公開までの失敗では公開した本体を旧内容へ戻す。v1 と移行 backup も一時ファイルの fsync と rename を使う。

本体と索引がともに変わる通常保存では、変更前後の値を `worktree-expiry-transaction.json` に schema 2 で記録し、本体を置き換える前に永続化する。読取りは索引が指す確定版を参照し、必要な本体は検証済みのジャーナルから読む。次の排他 `load` / `refresh` が、索引の公開前なら本体を巻き戻し、公開後なら確定版へ揃える。ジャーナルが示す変更前後のどちらとも一致しない値があれば `registry_ownership_journal` で停止し、状態を保持する。本体だけの更新には一時ファイルと rename を使う。

worktree expiry は同じファイル名の schema 1 を使い、ジャーナルの永続化を確定点とする。未完了の場合は書込み用 `load`、`suspend`、`refresh`、保存を `registry_expiry_journal` で拒否する。復旧は期限切れ処理が従来の所有権ロックと registry の排他ロックを保持して行い、完了後に書込みを再開できる。
