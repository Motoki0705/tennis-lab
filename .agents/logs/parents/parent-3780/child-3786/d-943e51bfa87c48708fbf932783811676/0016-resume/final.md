[PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) を `f312ea206473d4c8aaac9c60bd28cdd54940d5ae` に更新しました。本文は `Closes #3786` で始まり、push前の規約テスト278件の合格と所要220.27秒を記録しました。

同じ3クリップの元動画から別の出力先へ生成する通し検証を、共有キューに1件登録しました。結果受領後に、サーブ番号、注釈の品質、作業ファイルの残存、目録とチェックサムを照合します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203177069340718550_2026-12-09T13-28-50-659281449Z_1130405_i3786-combined-full.job"]},"pr":3989,"head":"f312ea206473d4c8aaac9c60bd28cdd54940d5ae","verification":[{"status":"passed","summary":"対象HEADでpush前の規約テスト278件に合格。pytest 216.10秒、prepush 220.27秒、終了値0"},{"status":"passed","summary":"合成4件、pre-commit、実機サンドボックスの外部一時領域への書き込み拒否を確認。比較元目録のSHA256が指定値に一致"},{"status":"not_run","summary":"修正版による実データ3クリップの通し検証は共有キューの結果待ち"}]}