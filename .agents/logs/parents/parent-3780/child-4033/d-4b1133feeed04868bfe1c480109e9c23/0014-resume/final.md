実装を [PR #4126](https://github.com/Motoki0705/tennis-lab/pull/4126) にpushしました。検証したHEADは `21e2b5a8b601af27a146942a4248ad8b45ab8dbd` です。pytest 50件、pre-commit、push前の規約テスト272件が通りました。

保存済み入力のCPU照合で、`clip_000` と `clip_001` の位置合わせ行列は全視点で従来と一致しました。`clip_002` は固定校正の照合と4選手の入力組み立てを通過し、採用観測の再投影残差はP95で8.59 pxでした。

`clip_000`〜`clip_002` の実データ通し実行を、新しい出力先と段ごと4時間の期限で1回登録しました。結果受領後、レビュー待ちへの到達、注釈の監査、公開構成の差を [記録PR #4127](https://github.com/Motoki0705/tennis-lab/pull/4127) に追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203151508482223212_2026-12-09T20-34-51-517776787Z_3425077_i4033-continuous-direct.job"]},"pr":4126,"head":"21e2b5a8b601af27a146942a4248ad8b45ab8dbd","verification":[{"status":"passed","summary":"影響範囲pytest50件、pre-commitのruff・mypy、push前規約テスト272件に合格"},{"status":"passed","summary":"保存済み入力のCPU照合でclip_000とclip_001の位置合わせ行列が一致し、clip_002の採用4選手の入力組み立てが完了"},{"status":"not_run","summary":"実データ3クリップの通し実行を共有キューに1回登録し、結果待ち"}]}