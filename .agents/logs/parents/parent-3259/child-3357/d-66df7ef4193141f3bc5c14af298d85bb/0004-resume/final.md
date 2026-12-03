正式レビューの major 3件を修正し、同じブランチ `codex/parent-3259-issue-3357-primary` に push しました。各指摘への対応と検証結果を ready PR の本文に追記しました。[PR #3372](https://github.com/Motoki0705/tennis-lab/pull/3372)

- 版が混在する間も、確認済みの終端状態と時刻を記録します。見積もり情報は互換版が揃ってから回収します。
- 稼働 worker の対応を確認してから見積もり操作を受理します。旧版の完了レコードには残存する見積もりを転記し、すでに削除された初回値は不明として扱います。
- worker が使う GPU ロックを起動時に固定し、表示側で照合できない場合は `unknown` と理由を返します。

完全 HEAD は `1174c46ad109e70d13ad537bd25b7e50e6399b4c`。回帰48件、pre-commit、規約テスト286件が通過しました。規約テストの所要は308.53秒です。同じ HEAD の CI はキューに登録済みです。共有キューへの導入と実 GPU 検証は未実施です。[CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47043013428)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}