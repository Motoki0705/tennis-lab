同じbranchの2本目として [PR #3791](https://github.com/Motoki0705/tennis-lab/pull/3791) をreadyで作成しました。完全HEADは `fd2c59159536a6f0afe87d0c42e06085f55aa73e` です。

- 未起動と検証待ちからの再開を新規修正の回数から除外しました。上限の応答に内訳を表示し、親が続行を指定すると同じ作成ワーカーへ戻ります。
- `merge-abandon` で、未マージのまま閉じたPRの進行を終了できます。#3757の実環境の写しで、未解決の2件と取り下げ理由が残ることを確認しました。

最終HEADで回帰76件、push前の規約テスト195件、pre-commitに合格しました。

マージ後は次を実行し、同じrunの `merge-status` で `withdrawn` と指摘2件を確認してください。

```bash
tl parent --parent 3700 merge-abandon \
  --run-id parent-3700-254f76c88f0f456b9695b6397f3da3b1 \
  --pr 3757 --reason '後継PR #3768 に引き継いだため'
```

#3721の受入証拠は現在 #3757 に付いています。受入時は、マージ済みの #3725 の検証を `verify-result --child 3721 --pr 3725 --evidence-file FILE` で登録できます。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3791,"head":"fd2c59159536a6f0afe87d0c42e06085f55aa73e","verification":[{"status":"passed","summary":"最終HEADで回帰76件（110.33秒）、規約テスト195件（102.10秒）、pre-commitのRuffとmypyに合格"},{"status":"passed","summary":"実環境の写しで #3764・#3768 の修正回数を照合し、#3757 の取り下げと未解決2件の記録を確認"},{"status":"not_run","summary":"#3757 の本番進行の取り下げはマージ後に親が確認"}]}