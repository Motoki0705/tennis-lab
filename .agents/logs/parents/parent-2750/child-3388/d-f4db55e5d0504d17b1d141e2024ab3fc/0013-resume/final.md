HEAD `e4c5456bc2825d557257f10fb37767678a837ea4` に修正をコミットしました。M1 は固定 snapshot の会話終端 `<|im_end|>`（248046）を停止条件に加えました。M2〜M4 は vLLM の `LLM.chat` に切り替え、標準の停止・デコードと実効 `SamplingParams` を記録します。M4 の思考モードでは思考と最終回答を保存し、厳格採点で未完の思考を `truncated` として集計します。

関連 pytest 34 件と pre-commit が通過しました。meiji-ia では、動画の画素と時刻が標準の `video_url` 経由で保持されることを合成入力で確認しました。先行 LSF 3476 では M4 の BF16 読み込みが完了し、ピーク VRAM は 54,903 MiB でした。

規約テストの成功を確認後、同じ HEAD を meiji-ia に反映し、M1〜M3 各20件の短時間検証を行います。修正版の本番計測と ready PR は未完了です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T112845Z_018dbfb9460d_prepush"]}}