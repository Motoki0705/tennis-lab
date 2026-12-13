#4630（#4569）が main に入りました（merge commit 6bb0dd338612c979f14afaf99161e764dcde3321）。[マージ順の判断](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7662331825) のとおり、PR #4651 に最新の main を取り込んでください。

- 試しにマージすると17ファイルが衝突します（`visualization/{io,preview,review}`、`data/__init__.py`、`scripts/prepare_data.py`、`configs/visualization/default.yaml`、README、関連テスト）。可視化は #4651 の版を基本とし、#4630 で変わった学習 API（窓・教師・DataModule、評価の参照）に合わせてください。`data/windows/all_frame_preparation.py` は #4630 で削除済みなので、削除のままにします。#4651 の変更がほかで必要なら、新しい入口へ移してください。
- #4630 の正式レビューでは、4cam の端点の座標変換（B1）、人工遮蔽の基準（B2）、holdout の参考指標マスク（B3）、shard SHA の照合（B4）、出力先と入力 root の重複拒否（B5）が修正されています。可視化・レビューがこれらの関数を使う箇所では、#4630 の契約に従ってください。
- 取込み後に、関連テスト、pre-commit、push 前の規約テスト、実データ統計（3出自の digest と件数が #4445 の記録と一致すること）、全体 CI の比較（同時期の main と比べて PR 固有の失敗0件。収集エラー・PostgreSQL を含む）を確認して報告してください。
- push したターンでは wait を報告しないこと。CI を待つときは、push の後に一度報告を返し、次のターンで wait を報告してください。
