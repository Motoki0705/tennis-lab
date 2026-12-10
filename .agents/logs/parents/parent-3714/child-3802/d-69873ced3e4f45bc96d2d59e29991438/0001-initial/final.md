#3802 の実装を `ea2cbd9c2d0968d4224e3e2b7e4672ee7a1c919d` にコミットしました。打点と着弾点を前後の飛行から推定し、サブフレーム時刻・位置・誤差を保存します。得点規則は従来の時間窓の証拠を読み続けます。

| V6 の検証項目 | 変更前 | 変更後 |
|---|---:|---:|
| 打点ゾーン保留 | 164/330（49.7%） | 48/330（14.5%） |
| 着弾深さ保留 | 61/226（27.0%） | 18/226（8.0%） |
| ライン判定の確定 | 162/173 | 163/173 |
| ライン判定の誤り | 0 | 0 |

深さは旧版で位置が保存されていた同じ226着弾を比較しました。Issue本文の239件は固定DBから再現できませんでした。test は件数のみ集計しています。 [#3802 の進捗記録](https://github.com/Motoki0705/tennis-lab/issues/3802#issuecomment-7488454529)

pre-commit と対象検証は通過しました。コミット版のV6再生成、回帰テスト、push前検査の結果を待っています。PostgreSQL 検証は専用コンテナ `tennis-lab-3714-3802-tests` を使っています。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T161604Z_f72204ec092f_issue-3802-v6-final","20261207T161605Z_6fab5c488397_issue-3802-regression","20261207T161642Z_fcd849a565f8_issue-3802-prepush"]},"pr":null,"head":"ea2cbd9c2d0968d4224e3e2b7e4672ee7a1c919d","verification":[{"status":"passed","summary":"実装コミットでpre-commitのRuffとmypyに合格"},{"status":"passed","summary":"合成軌道、旧版の再生成、得点規則とWebの対象検証に合格"},{"status":"passed","summary":"V6の先行比較でゾーン保留48/330、深さ保留18/226、ライン確定163/173、誤り0件"}]}