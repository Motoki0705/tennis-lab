multiview-v6 の身体配置・組立をCPUで再生し、採点するCLIを追加しました。ready PR の HEAD は `6946b618dd541cf940fef669bebeb6f0b979d8a1` です。 [PR #3317](https://github.com/Motoki0705/tennis-lab/pull/3317)

- v6 validation 11 clip の基準値は、mesh可用率 **99.664651%**、消失 **46区間**、幾何参照と135°以上ずれた **22 player-frame**、frameをプールした heading P95 **17.337520°** でした。最終HEADで再生出力と参照のハッシュが一致し、全11指標の差と95%区間は厳密に0でした。
- 公開SceneResultとの有効mask・棄却理由コードの差は0件で、root位置差の最大は約77 µmでした。v5 E0の全11指標と幾何参照22配列は #2743 の記録に一致しました。
- 関連pytest **62件**（新規16件）、規約テスト **292件**（280.56秒）、pre-commitが通過しました。事前登録の拒否と許可は人工データで確認しました。実testとGPUの実行は0件です。

PR CIの起動を確認しました。完了確認と統合レビューは親へ引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}