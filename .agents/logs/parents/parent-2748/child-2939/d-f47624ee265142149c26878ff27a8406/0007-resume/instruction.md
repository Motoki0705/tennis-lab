# #2939 続きの指示（記録の PR を作る）

実装の PR #2998 は main にマージされました（`bcd0ec5e5c8df858e6f3ed5f6d4dcae240c0140b`）。C6 の記録の PR #3003 もマージされました（`5c4810a94548966ecb8a09115d17deb352dac15c`）。

1. `git fetch origin` を実行し、`origin/main` を記録の branch（`codex/parent-2748-issue-2939-record`、HEAD `f45fe6721aa87a0635d2431fcf8e06af2a9f4964`）に取り込みます。
   - C6 のノード（`run-i2961-*`）は main から入ります。記録の branch に C6 の記録を重ねていた場合は、main の版と衝突しないように解消します。
2. 確かめること
   - C6 の記録への相対リンクが、main の上で正しく解決すること
   - 再現の手順が参照する実装の HEAD が、マージ済みの `933ffe19` と矛盾しないこと
   - knowledge の番号が、`origin/main` の `.sequence` と衝突しないこと
3. 検証
   - `kg_repro_paths.py --strict`
   - `kg_validate.py --check-summary --base-ref origin/main`
   - 記録の再現は、前のターンで空の DB から最後まで実行し、バイト一致を確かめています。src に違いがなければ、その結果を使って構いません。
     - 比べるのは、マージ済み main と `933ffe19` の `src`・`uv.lock`。
     - 違いがあれば、再現をやり直します。
4. 記録の PR を作ります。
   - `--base main`、ready、本文は日本語にします。
   - `Refs #2939` を書きます（`Closes` は使いません）。
   - 本文には、次を書きます。
     - ノードの一覧
     - 3モードの主表
     - 置き換えの要点
     - 打者だけの置き換え
     - observed 境界
     - 分割していない映像の節の要点
     - 検証の結果
   - ローカルの絶対パス・セッション ID・メールアドレスは書きません。
5. CI の結果を待たずに報告して構いません。

## 最終報告
- 記録の PR の番号と HEAD
- 取り込んだ main の SHA
- 検証の結果
- CI の状態
