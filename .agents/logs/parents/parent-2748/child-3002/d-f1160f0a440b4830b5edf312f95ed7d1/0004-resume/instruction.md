# #3002 続きの指示（記録の PR を作る）

実装の PR #3007 は、main にマージされました（`7f3804c1c6181aefdf246848435b51163963c938`）。
親は、v3 のダンプを人間に渡しました。人間の Hugging Face の非公開 dataset の `v3/` にあります。

1. `git fetch origin` を実行し、`origin/main` を記録の branch に取り込みます。
   - branch は `codex/parent-2748-issue-3002-record`、HEAD は `18bda5cb`。
2. 確かめること
   - knowledge の番号が、`origin/main` の `knowledge/nodes/tennis_scene/.sequence` と衝突しないこと（C8 は 150 から使う）
   - 再現の手順が参照する実装の HEAD が、マージ済みの main と矛盾しないこと
3. 再現と検証
   - マージ済みの main と `415cde01` の `src`・`uv.lock` を比べます。
     - 違いがなければ、v3 の作成時の実行結果を、そのまま証拠に使って構いません。
     - 違いがあれば、マージ済みの main のコードで、空の DB から v3 の生成と統計 CSV の書き出しをやり直します。そして、v3 の統計 CSV とバイト一致することを確かめます。
   - `kg_repro_paths.py --strict`
   - `kg_validate.py --check-summary --base-ref origin/main`
4. 記録の PR を作ります。
   - `--base main`、ready、本文は日本語にします。
   - `Refs #3002` を書きます（`Closes` は使いません）。
   - 本文には、次を書きます。
     - ノードの一覧
     - v1〜v3 の各ダンプの SHA-256・サイズ
     - 指標ごとのセルの数の要約（high だけ／幾何なし／幾何あり）
     - 幾何と GT の一致
     - レビューの修正の要点
     - 検証の結果
   - ダンプ本体は Git に入れません。
   - ローカルの絶対パス・セッション ID・メールアドレスは書きません。
5. CI の結果を待たずに報告して構いません。

## 最終報告
- 記録の PR の番号と HEAD
- 取り込んだ main の SHA
- 再現をやり直したかどうかと、その結果
- 検証の結果
- CI の状態
