E014 の事前診断と映像確認を完了し、局所配置を実装しました。保存 GVHMR の回転量で除外すると、映像で問題を確認した3区間だけが外れました。残る6区間の仮置換では、強い参照との差が135°以上の行は22→15行で、clip別の135°以上の件数と P95 が悪化した clip は0でした。この除外規則は validation の映像判定に合わせて決めました。 [実験記録](https://github.com/Motoki0705/tennis-lab/blob/dded860a3caec44aceab5609a3c1347e408f3de3/outputs/e014/E014.md)

実装は `dded860a3caec44aceab5609a3c1347e408f3de3`。関連 pytest 137件と pre-commit が通過しました。2設定を `eea058e4c02f251420ebde902271bf4dfdfbded8` に事前登録し、無効対照と候補の validation 再生を開始しました。採点、配列のバイト一致、Q1〜Q5 はジョブ結果を受け取ったターンで確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T074413Z_432a0c651a10_e014-validation"]}}