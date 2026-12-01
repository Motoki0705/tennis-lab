固定testは、最初に保存した4本×8条件のreplayから集計を復旧しました。B0×S1とB0×S0は全員mesh有効3,061時刻、参照headingのp95 19.917°で一致しました。R1×S1は手首速度誤差の増加が1.062 m/sで許容幅を超えました。R2×S1はcoverage・再投影・運動保持の基準を外れました。採用候補は事前に固定した **S1＋B0** です。[固定testの全条件表](https://github.com/Motoki0705/tennis-lab/blob/352416cc7f75e27240b38bcebd2b84cf10b82ff2/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md%23%E5%9B%BA%E5%AE%9Atest%E3%81%AE%E7%B5%90%E6%9E%9C)

testの記録は `352416cc7f75e27240b38bcebd2b84cf10b82ff2` にコミットしました。試行回数を持つ非収束区間の集計、B0の8本のtraceとphase 1の一致、既存テスト48件を確認しました。回復動画は、入力・設定・coverage・残差作業量を比較するよう照合処理を修正し、再投入しました。動画の検証後に記録PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T113732Z_d9693740749e_placement-sbr-recovery-review-retry"]}}