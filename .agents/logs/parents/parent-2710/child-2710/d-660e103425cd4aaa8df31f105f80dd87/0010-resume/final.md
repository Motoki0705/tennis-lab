GPU上で3高度・両方位の影を検証し、計3,720点すべてがCPU参照と一致しました。薄板の遮蔽も確認しました。ジオメトリは1更新して保存できましたが、再開時にNumPy型の学習率が `weights_only=True` の読込で拒否されました。

学習率を同値のPython `float` として保存するよう修正し、Adam状態の保存・ハッシュ照合・再読込がCPUで通過しました。同じ条件でfixtureを再投入しました。 [GS-IR固定commit `a1e9d6baa70b7e9d3d1b9ed1906d22ec09a554c2`](https://github.com/Motoki0705/GS-IR/tree/a1e9d6baa70b7e9d3d1b9ed1906d22ec09a554c2)

終了した3件のGPUキュー占有は累計約116秒です。ローカルHEAD `6c8914412cfc09977b550ce14063fa8338933210` のpushはpre-pushの再検証後です。GPUでの再開、bake・材質分解・線形描画、本番費用は未確認です。 [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203809502766114123_2026-12-02T05-48-17-233885876Z_3491908_i2710-gsir-fixture-resume.job"]}}