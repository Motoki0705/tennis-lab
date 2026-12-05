E013 の診断は両モードで完了し、38件の出力を照合しました。無介入で複数の観測群が単独で値を決めた項目は、現行141件、新版144件で、すべて一致しました。C20 の誤確定には、互いに異なる単一値を出した観測群の組がありませんでした。 [診断集計](https://github.com/Motoki0705/tennis-lab/blob/4e68cb1593786ea1ca7ace26127711b33f871512/outputs/e013/diagnosis-summary.json)

候補の規則は「同じ点で、ある観測群が確定値を一意に支持し、別の観測群の最小費用経路がすべて具体的な別値を出す場合だけ保留」です。候補計測前に `4e68cb1593786ea1ca7ace26127711b33f871512` へコミットしました。単体テスト86件、pre-commit、無介入47点の固定採点スモークが通過しました。

主評価28条件と固定 `compare`、C20 の36条件を投入しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T024153Z_fbf595f65ccf_e013-main","20261205T024153Z_8c15ebfe1ee0_e013-c20-unconstrained","20261205T024153Z_c89927c9cad6_e013-c20-match-complete"]}}