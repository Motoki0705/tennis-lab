最新ツリーで設定監査396件、アーキテクチャ境界19件、共有メモリ検査2件の計417件が通過しました。FD上限エラーが出たファイルも単独再実行で10件すべて通過し、Ruff・mypyも成功しました。

PR作成には、現行CIが直接読み込む `knowledge/` の2本に残る旧 import の移行が必要です。現行ツリーでは代表3件が `ImportError` で失敗し、一時コピーで各1行を正規パスに更新すると3件とも通過しました。[baseline_pytorch.py](https://github.com/Motoki0705/tennis-lab/blob/23bcb7016565665cc0c302ce58a16ecf313bdad1/knowledge/runs/run-meiji-player-model-comparison/baseline_pytorch.py#L25) [speed_models.py](https://github.com/Motoki0705/tennis-lab/blob/23bcb7016565665cc0c302ce58a16ecf313bdad1/knowledge/runs/run-person-model-speed-baseline/speed_models.py#L29)

過去の `knowledge/` を保全する指示の例外として、この2行を #2788 のPRに含めてよいか判断をお願いします。先行PR #2791 は open で、#2788 の差分はステージ済みです。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}