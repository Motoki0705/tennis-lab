実装HEAD `5b4147ffde7e2e713bf4a0617fab685cb83b3c66` で、push前の規約テスト425件と影響範囲のpytest 1,229件が通過しました。

実データのWeb用DBは、参照ダイジェストと再構築時のメタデータを補正すると、終了原因69点、統計3,412セル、主要14表が移行前の基準と一致しました。位置推定の入力は23項目のうち22項目がバイト一致し、`match_sequence_runs.source_head` だけの差で過去2回の入力ハッシュを再現できました。

後段のWeb APIテスト3件は、実データ用のC16設定がテスト環境に引き継がれて失敗しました。設定を実データの公開処理に限定し、ハッシュの比較証拠とあわせて記録HEAD `16c56649a7acecf4f952acd79446c9b87bedde96` にコミットしました。Web用DBジョブ全体と記録再現の再実行を開始しました。[Issue #3783 の進捗](https://github.com/Motoki0705/tennis-lab/issues/3783#issuecomment-7492140799)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T183304Z_11f7c3c0bb14_annotation-web-isolated","20261207T183304Z_a2fe5a854b55_annotation-record-final"]},"pr":null,"head":"5b4147ffde7e2e713bf4a0617fab685cb83b3c66","verification":[{"status":"passed","summary":"実装HEADでpush前425件と影響範囲1229件が通過"},{"status":"passed","summary":"実データの終了原因69点・統計3412セル・主要14表を照合し補正後の差分0。位置推定ハッシュの差を実装HEADの1項目で再現"},{"status":"failed","summary":"修正前のWeb用DBジョブ後段で実データのC16設定がテストに引き継がれ3件失敗。設定の適用範囲を修正して再検証中"}]}