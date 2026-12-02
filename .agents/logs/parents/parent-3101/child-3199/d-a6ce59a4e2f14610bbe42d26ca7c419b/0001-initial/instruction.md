# #3199 第1段階: registryと親CLIの基盤を実装する

担当Issue #3199 の本文（具体的な変更内容・対象外・Acceptance checklist）を実装範囲とする。親 #3101 の「全体方針・合意事項」と、[調査結果](https://github.com/Motoki0705/tennis-lab/issues/3177#issuecomment-7321435650) の 1・2・4 節を設計の根拠にする。調査は main `409c6bebc07b` 時点なので、現在の main で行番号と挙動を確かめ直す。

## 守ること

- **手動親の2件目の取得は、この段階では解禁しない。** `policy.registration()` と `handoff --accept` の「同じセッションの別の担当」の拒否は、現行の挙動を保つ。Rust・Pythonのregistryが複数担当の状態を読み書きできることは、fixtureやstateを直接組み立てるテストで確かめる。
- 自律親の判定は、欠損・不一致のときに手動扱いへ倒さない（静かなフォールバックを作らない）。判定できなければ担当の追加を拒否し、理由を返す。
- Rust registry を変えたら、native README の手順に沿ってビルド・テストし、Python側の契約テストと整合させる。有効世代のバイナリの扱い（manifest・ハッシュ）を壊さない。
- `tl parent summary --text`（`--parent` なし）と `tl parent assignments` は、親の操作・判断記録に仮の親番号を渡さず、セッション単位の入口として実装する。公開出力にセッションIDや私的なパスを出さない。
- 既存の稼働中データ（`display_summary` を親記録に持つ旧形式）を読めなくしない。旧形式から新しいセッション記録への本番の移行は第4段階（#3101 の子）で行う。この段階では、セッション記録がない場合の読み方を明示的に定め、テストする。
- parent README（必要なら native README）を、仕様の正本として更新する。parent-session skill の手順の書き換えは第5段階で行うので、ここでは触れない。ただし、既存の手順と矛盾する変更をした場合は報告する。

## 引き渡し

必要なローカル検証と pre-commit を通して commit し、共通指示の規約テスト（`scripts.ci_metrics.prepush`）を実行してから push する。`Closes #3199` を書いた ready PR を日本語で作成し、Acceptance checklist の各項目に対する証拠（テスト名・実行結果）を本文に載せる。PR番号・完全なHEAD・規約テストを含む検証結果を報告し、PR CI の完了前に `state: "done"` を返す。

設計上の判断で、合意（#3101 の全体方針）や #3199 の範囲を変える必要が出たら、実装を止めずに独立した部分を進め、`needs_parent` で理由と選択肢を返す。
