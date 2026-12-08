#3802 の実装と検証が完了しました。打点・着弾点を前後の軌道から推定し、サブフレーム時刻・位置・誤差を保存します。実装 [PR #3811](https://github.com/Motoki0705/tennis-lab/pull/3811) と再現記録 [PR #3814](https://github.com/Motoki0705/tennis-lab/pull/3814) は ready です。

| V6 の検証項目 | 変更前 | 変更後 |
|---|---:|---:|
| 打点ゾーン保留 | 164/330（49.7%） | **48/330（14.5%）** |
| 着弾深さ保留 | 61/226（27.0%） | **18/226（8.0%）** |
| ライン判定の確定 | 162/173 | **163/173** |
| 確定したライン判定の誤り | 0 | **0** |

深さは固定DBで着弾位置を確認できた同じ226件で比較しました。ライン判定の確定は train で130件から131件、val で32件から32件でした。Auto では既存のサーブ分類に由来する不一致1件が残っています。test は件数のみ集計しました。

Python 回帰822件、フロントエンド44件、push 前規約検査289件に合格しました。再現コマンドで集計と照合表5ファイルの SHA-256 が一致しました。PostgreSQL 検証には `tennis-lab-3714-3802-tests` を使用しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3811,"head":"ea2cbd9c2d0968d4224e3e2b7e4672ee7a1c919d","verification":[{"status":"passed","summary":"V6でゾーン保留14.5%、深さ保留8.0%、ライン確定163/173・誤り0件"},{"status":"passed","summary":"Python回帰822件、フロントエンド44件、Ruff・mypy、push前規約検査289件に合格"},{"status":"passed","summary":"記録PR #3814のHEAD 4a62f73ae4528587224a647fa2d4aeac8e0a99c0 で再現実行に成功し、出力5ファイルのSHA-256が一致"}]}