FD 上限を1024に揃え、`test_shared_clip_execution.py` を `-n 0` で再実行して10件すべて通過しました。共有メモリの形式・索引・鮮度検査と Ruff・mypy も通過しました。最新ツリーの設定監査・アーキテクチャ検査は実行中です。

現行CIが読み込む `knowledge/` の2本に旧 import が残っており、代表3件で `ImportError` を再現しました。

- [baseline_pytorch.py](https://github.com/Motoki0705/tennis-lab/blob/23bcb7016565665cc0c302ce58a16ecf313bdad1/knowledge/runs/run-meiji-player-model-comparison/baseline_pytorch.py#L25)
- [speed_models.py](https://github.com/Motoki0705/tennis-lab/blob/23bcb7016565665cc0c302ce58a16ecf313bdad1/knowledge/runs/run-person-model-speed-baseline/speed_models.py#L29)

一時コピーで両ファイルの `PipelineRuntimeConfig` の参照先だけを更新すると、3件すべて通過しました。過去の `knowledge/` を保全する指示があるため、この2行を #2788 の PR に含めてよいか判断をお願いします。先行 PR #2791 は open です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T021730Z_ef01d6a08a5e_issue-2788-latest-tree-validation"]}}