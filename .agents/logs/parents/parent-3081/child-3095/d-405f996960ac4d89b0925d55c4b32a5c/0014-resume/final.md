[#3190](https://github.com/Motoki0705/tennis-lab/pull/3190) を `Closes #3095` 付きの統合 PR に更新しました。HEAD は `8b52056056409a428b8f233ec6a5cd8afc20292a` です。対象テスト76件が46.95秒、規約テスト279件が204.17秒で成功し、pre-commit も通過しました。#3262 と #3288 は統合先を記して閉じました。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46917340567)

両環境で同じ HEAD・設定と、Drive で固定した31点の入力を使います。WSL の `e2e-3095-clip037-shared` は共有 training queue で実行中です。meiji-ia は CPU 1スロットを明示した LSF 投入と Drive からの回収を起動し、投入受付を待っています。SceneResult の生成・可視化・差分比較は未確認です。[投入の記録](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7350755860)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T154102Z_e13de51fb16f_e2e-3095-meiji-shared-recover"]}}