正式レビューのmajor 3件を修正し、同じブランチへpushしました。検証結果もPR本文に追記しました。[PR #3058](https://github.com/Motoki0705/tennis-lab/pull/3058)

- ブランチ `codex/parent-2891-issue-3043-primary`
- HEAD `f1af531c7e85ba624e188d945b065469704bae51`

`inspect-worker` と `wait-worker` は取得したrunの通知IDを返します。結果取得、手動再開・置換、停止確認、レビュー登録では、操作に対応する通知だけを対応済みにします。

偽サービスで、監視の起動拒否と受付後のSIGKILLがそれぞれ通知1件になることを確認しました。掲示板名が未割当でもHerdr行が追加・消去されます。別のstate-dirを使うagyのmerge進行は `awaiting_hook` に戻しました。

major回帰8件、既存回帰33件、関連規約148件、pre-commitが通過しました。修正HEADのCI確認は親へ引き渡します。実運用のp90はマージ後の計測項目です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}