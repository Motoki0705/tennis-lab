親の再計測を独立に再集計し、点別・種類別の表を記録 PR に反映しました。先行する2構成の記録も残しています。実装 PR #3826 は本文のみ更新し、issue #3806 に最終結果と未達条件を1件のコメントで報告しました。 [記録 PR #3823](https://github.com/Motoki0705/tennis-lab/pull/3823) · [issue コメント](https://github.com/Motoki0705/tennis-lab/issues/3806#issuecomment-7496376725)

既決31点の勝者と終了原因を全件維持し、新規確定は0点でした。全種類の再現率を維持し、val の物理打球の誤検出は17→16件、確定バウンドは81/81件が人手と一致しました。`clip_016` は直接観測が不足していたため保留です。重複の全解消と勝者の増分は未達で、親判断により採用条件から外しました。

3構成の再集計、`kg_validate.py`、`kg_repro_paths.py` はすべて通過しました。記録 PR の完全 HEAD は `deae759cf707dde8470ab8a907e3952256fac957` です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3823,"head":"deae759cf707dde8470ab8a907e3952256fac957","verification":[{"status":"passed","summary":"実装HEAD b22a8f9a6043c3ebf531b90f1772773a632f9533 の58点を再集計し、既決31点維持、新規確定0点、確定バウンド81/81件一致を確認"},{"status":"passed","summary":"記録HEADで3構成の再集計、kg_validate.py、kg_repro_paths.pyに合格"}]}