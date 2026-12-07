実装 PR [#3811](https://github.com/Motoki0705/tennis-lab/pull/3811) を ready で作成しました。

V6 では打点ゾーンの保留が **164/330件 → 48/330件（14.5%）**、着弾深さの保留が **61/226件 → 18/226件（8.0%）** になりました。ライン判定は誤り0件のまま **162/173件 → 163/173件** が確定しました。深さは固定DBで着弾位置が保存されていた同じ226件を比較しました。Auto の既存のサーブ分類に由来する不一致1件は残っています。test は件数のみ集計しました。

Python 回帰822件、フロントエンド44件、push 前の規約検査289件に合格しました。PostgreSQL 検証には `tennis-lab-3714-3802-tests` を使用しました。記録専用 PR は、同梱の再現コマンドが集計と照合表の SHA-256 を再現するか確認中です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T162847Z_9e76f4127358_issue-3802-record-repro"]},"pr":3811,"head":"ea2cbd9c2d0968d4224e3e2b7e4672ee7a1c919d","verification":[{"status":"passed","summary":"最終HEADで固定V6を再生成し、ゾーン保留48/330、深さ保留18/226、ライン確定163/173・誤り0件を再現"},{"status":"passed","summary":"Python回帰822件、フロントエンド44件、コミット時Ruff・mypyに合格"},{"status":"passed","summary":"push前の規約検査289件に合格。独立jobで274.20秒"},{"status":"passed","summary":"記録worktreeでkg_validateとkg_repro_pathsがエラー0件"}]}