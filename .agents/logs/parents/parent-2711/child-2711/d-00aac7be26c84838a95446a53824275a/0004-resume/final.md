PR #2851 の修正を同じブランチの `27d6637482d43a95adbfda2588d600b39fd58e98` にコミットしました。

- `outputs` と `.spin` を含む書き込み先を検査し、共有リンクを検出すると明示許可なしでは停止します。実worktreeで `outputs` を含む共有先の表示と終了コード1を確認しました。
- scene setupと `doctor` は固定commitから外れたsubmoduleやローカル変更を拒否します。setupが初期化するのは未初期化のsubmoduleだけです。
- GPU用profileでTorchのデバイス可視性を確認し、sceneでは全GPUに対するCUDA拡張の互換性も確認します。
- `doctor` にlockfileの整合確認とNHTの警告を戻し、profileの振り分けを `src/tennis_scene/installation_cli.py` に移しました。

関連pytest 249件、Ruff、mypy、pre-commit、シェル構文検査が通過しました。新HEADの独立clone検証を起動済みです。結果の照合後にpushし、PR本文の実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T051607Z_403f49746c01_spin2711-review-dev","20261129T051607Z_848c5b355f0f_spin2711-review-scene"]}}