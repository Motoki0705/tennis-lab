E014 の検証を完了しました。両設定とも基準比で適格で、E008 の回収90行を維持しました。置換区間外の全配列は E008 と一致し、置換した計9区間の映像で明確な悪化は確認されませんでした。

E008 比で、強い参照との差が135°以上の22行と heading P95 は同じでした。弱い参照との差が135°以上の行は両設定で24→13行、90°以上は76→53行（G90F45）・48行（G60F45）でした。強い参照での改善を見込んだ R02 は再投影ゲートで全体を戻し、R22 は旋回規則で対象外になりました。旋回規則は validation の映像に合わせて決めています。

事前登録の同点規則では **G90F45** が先になります。実装は `codex/parent-3277-issue-3308-e014` の `dded860a3caec44aceab5609a3c1347e408f3de3`。関連 pytest 137件と pre-commit が通過しました。 [実験記録](https://github.com/Motoki0705/tennis-lab/blob/dded860a3caec44aceab5609a3c1347e408f3de3/outputs/e014/E014.md) · [子Issueの検証証拠](https://github.com/Motoki0705/tennis-lab/issues/3308#issuecomment-7372115461)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}