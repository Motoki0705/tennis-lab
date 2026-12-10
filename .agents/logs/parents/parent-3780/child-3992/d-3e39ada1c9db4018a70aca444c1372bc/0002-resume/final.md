承認された4欄326件の変換を進め、検証用ツリーへのイベント成分69本の配置まで確認しました。書き込み見積もりは約351 MBです。[#3992 の進捗と置換例](https://github.com/Motoki0705/tennis-lab/issues/3992#issuecomment-7512325850)

開始時の main `259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4` で、`clip_027` のイベント成分はCPUでの通常再実行とバイト一致しました。レビュー38行の付け替えと69ポイントの照合、試験データでの適用・復旧、既存単体テスト31件も通りました。

元と候補の試合目録の検証、および変換前のDB・Web構築の結果を待ちます。対照DBの初回はPostgreSQLの起動で止まり、専用ボリュームの設定を直して再開しました。再開後は変換後DB・Webの比較、学習の再準備、実データでの適用dry-runを進めます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T091559Z_6b988a36275c_i3992-stage-and-verify","20261208T092320Z_ceb7132a54c3_i3992-baseline-web-retry"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"固定mainでclip_027のCPU再実行と記述子がバイト一致し、レビュー38行と最終69ポイントを試験で照合"},{"status":"passed","summary":"同じmainで既存単体テスト31件に合格。試験データで適用前検査・適用・復旧を確認"},{"status":"not_run","summary":"変換後のDB・Web比較と学習準備の比較は試合目録検証の後に実行"}]}