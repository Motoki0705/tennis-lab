確認済みの手動結果を最終打球に結合し、PostgreSQL から指標辞書の31指標を再生成できるようにしました。分子・分母に使った点と打球は、元動画フレーム、V4 シーン、注釈・推定の出典まで JSON／CSV で照会できます。 [実装PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919)

- ready、base `main`、branch `codex/parent-2748-issue-2914-primary`、HEAD `bf8058f3ce871914c5bb22db3adc3c9cfcfd852a`
- 単体226件（6.13秒）、PostgreSQL 結合22件（17.21秒）、Ruff・mypy・pre-commit・`db check` が成功。#2827 との仮マージに競合はなく、取り込み後の Alembic head は `0003` の1本です。PR CI は親へ引き渡します。

69クリップの先行監査では、確認済み得点は A 32点、B 37点でした。ネット失点17件を終端打球へ結合し、打点高は324/330打球で測定、163/330打球でビンを確定できました。460セルの再生成結果は完全一致し、条件別セルから16打球・4カメラの元フレーム64件を照合しました。 [監査記録PR #2921](https://github.com/Motoki0705/tennis-lab/pull/2921)

個人・ペア・サーブ試行は PostgreSQL の fixture で検証済みです。実データでの監査は S3 のマージ後に同じ実装PRで続けます。multiview-v6 の確定集計は #2882 完了後です。 [S3のPR #2917](https://github.com/Motoki0705/tennis-lab/pull/2917) · [#2882](https://github.com/Motoki0705/tennis-lab/issues/2882)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}