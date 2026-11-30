# PR #2941 追加の修正: PR #2940（Rust Launcher）との結合

7件の修正（HEAD d26eb9d68c8fcb7f01604393f94a822c31d06ac7）を確認した。正式レビューの続きに進む前に、並行するPR #2940 の修正で決まった約束に合わせて、次の2点を直す。

PR #2940 のbranchは `origin/codex/parent-2903-issue-2928-primary`（HEAD 690555843a4e6b71e7bd9cedc514cf0063648d7c）にある。READMEは `.agents/ops/native/README.md`。`git show` で読める。

## 1. すべての入口を、契約の検索パスにある実ファイルへ対応付ける

PR #2940 のLauncherは、exec前に入口のmoduleの実体を確かめる。検索パスは `<gen>[local path]` と `<gen>` の2つである。対象は、packageの `__main__.py` か `.py` のmoduleで、見つからなければ `entry_missing` で終了78になる。

今の `entries.json` では、次の5つがこの確認に通らない。

| 入口 | module |
|---|---|
| `merge-gate` | `lib.ops_review.merge_gate` |
| `review-evaluation` | `lib.ops_review.evaluation` |
| `ops-report` | `opsreport.cli` |
| `ops-report-mcp` | `opsreport.mcp_server` |
| `ops-report-reproduction` | `opsreport.reproduction_server` |

どれも、`__path__` を書き換えるpackage（`.agents/ops/lib/ops_review/__init__.py` と `.agents/ops/opsreport/__init__.py`）を経由している。

- `__path__` の書換えに頼らず、実ファイルとして検索パスから辿れる形にする。
- 担当親が想定する方法は次のとおり。より良い方法があれば、理由を書いて選んでよい。
  - ops-reportのPython package（今は `.agents/ops/ops-report/opsreport/`）を、importできる場所（例 `.agents/ops/opsreport/`）へ移す。参照（systemd unit、install_units.sh、README、試験など）を更新する。旧い置き場所と、`__path__` のshimは同じPRで消す。
  - `lib.ops_review` については、まずshimが要る理由（名前の衝突など）を確かめる。そのうえで、入口を実体のmoduleに向けるか、衝突を解消してshimを消す。
- 全48入口について、Launcherと同じ規則で実体があることを確かめる試験を足す。`entries.json` の各moduleが、`<root>[local path]` か `<root>` の下に `__main__.py` または `.py` として存在することを、`git archive` のtreeで確かめる。

## 2. 補助プロセスへの世代の保護の引継ぎ（`TL_RUNTIME_GENERATION_FD`）

PR #2940 のLauncherは、execのときに世代ディレクトリのFDを開いたまま残し、その番号を `TL_RUNTIME_GENERATION_FD` で公開する。`tl --generation <id>` は、この変数があれば次のように動く。

- FDが `<generations>[local path]<id>` と同じディレクトリ（device・inode）かを確かめ、それを保護として使う。
- 変数があるのにFDが無効、または別の世代を指していれば、終了78で失敗する。

Python側では次を行う。

- `child_command()` で組み立てた `tl --generation` を直接の子として起動するときは、`pass_fds=(int(fd),)` を必ず付ける。
  - コマンドとpass_fdsを組で返すか、起動まで行う補助関数にするかは任せる。呼出し側が付け忘れない形にする。
- systemd-runなど、切り離して起動する経路では、`TL_RUNTIME_GENERATION_FD` を子の環境から外す。
- AIエージェントを起動する共通runnerでは、ほかの `TL_RUNTIME_*` と同じく、この変数も外す。
- 試験:
  - FDを渡すこと。
  - 切り離した起動と共通runnerで変数が外れること。
  - 変数がない世代の起動（Launcherの古い版や試験の環境）での扱い。黙って推測せず、どう扱うかを決めて試験する。

## 引き渡し

関係する試験とpre-commitを通し、同じbranchへcommit・pushする。PR本文の検証の節を新しいHEADで更新する。

報告には次を書く。
- 1と2の対応。
- 試験の名前。
- 完全な新しいHEAD。

PR CIの完了を待たずに `state: "done"` を返す。

なお、PR CIの `test_shared_memory_matches_the_generated_contract` は、JSTとUTCの日付の差で 09:00 JST まで失敗する。これはこのPRとは関係がないので、直さなくてよい。
