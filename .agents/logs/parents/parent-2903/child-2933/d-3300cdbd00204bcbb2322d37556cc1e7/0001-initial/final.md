親 registry の Rust 版を実装し、[ドラフト PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) を作成しました。HEAD は `a42679afc4d6b6c76cd8842ddbb0326316cffcf7` です。

Python の全件読込、重複キー検査、所有者照合、`deepcopy` 差分、分割保存を Rust に移しました。Python は `registry.lock` を管理し、`StateDirectory` で検証した FD を渡します。Rust は指紋が変わった記録を再検証し、変更した記録を保存します。同内容の原子的な置換は受け入れ、外部から同じ inode に書き込まれた場合は変更として扱います。v2 の詳細記録は取得時に検査し、候補世代の検査では全件を取得します。[親 registry の契約](.agents/ops/native/tl-registry/README.md)

置換前後で共通の契約試験11件が通り、最終 HEAD では追加分を含む17件が通りました。分割保存・競合・中断復旧の対象試験、一時世代からの CLI 実行、Rust workspace の検査、pre-commit も通過しました。

C1 と同条件の c5 計測、c1/c10、Rust の基本操作と IPC の計測、全体 pytest をローカルジョブに投入済みです。結果受領後に受入閾値と照合し、比較表と `parent_cli` の記録を追加します。親が3箇所の衝突を解消した `3acdf9fac5456df8556f1ec72ee563681f510287` を積み重ねの境界とし、先行 PR と C5 の入口切替後に正式レビューへ進めます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T234148Z_00c29afd3bcc_registry-profile-pytest"]}}