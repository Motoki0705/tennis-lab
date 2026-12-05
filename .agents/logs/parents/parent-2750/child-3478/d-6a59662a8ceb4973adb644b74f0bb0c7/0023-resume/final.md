正式レビューの major 2件を同じ PR に push しました。HEAD は `e0b7a9084862060e53b7a821e1949b2d0fdefd53` です。 [PR #3479 の対応コメント](https://github.com/Motoki0705/tennis-lab/pull/3479#issuecomment-7434802624)

- ネイティブ Qwen4 経路では、確保済みの GPU KV 容量が同時件数 × コンテキスト長を下回ると、生成前に停止します。両方の値を `run.json` に記録します。必要量と同じ場合の通過と、1トークン不足時の拒否を確認しました。M4 の既存の再開条件は維持しました。
- 再開時は、実効の生成設定、ライブラリの版、停止・思考終了 ID、文法と候補 seed のハッシュを照合します。不一致時は保存済みの記録と予測を保全します。

関連 pytest は99件通過・11件スキップ、push 前の規約テストは291件通過、pre-commit は通過しました。CPU で M4・M5 各848件を再採点し、保存指標との一致を確認しました。64件の比較でも分類指標は一致しました。

新 HEAD の CI と Knowledge library は実行中です。Labeler は起動失敗を記録しています。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47498450276) [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47498450274) [Labeler](https://github.com/Motoki0705/tennis-lab/actions/runs/47498448206)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}