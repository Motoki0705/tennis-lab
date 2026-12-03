固定後の test 85条件を1バッチで採点し、全条件の入力ハッシュが開発時と一致しました。26水準中17水準が3 seed すべてで事前基準を満たしました。サーブ欠落では正解経路を保持しても開始時刻の誤確定が生じ、強い勝者反転では正解遷移の包含が7〜9/11点に減りました。 [耐性試験の結果と代表例](https://github.com/Motoki0705/tennis-lab/blob/688095125b83a38aea54b0b4909e6a7d4edd46e4/knowledge/runs/run-i3391-match-sequence-robustness/README.md)

C19 を取り込んだ後も、C15・全試合 DP の無劣化対照は計時を除いて C18 とバイト一致しました。関連94テストが通過しました。固定時の [GitHub CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47117293481) で失敗した `video_batch` の2ケースは、統合後のローカル個別実行で通過しました。

結果の記録は `688095125b83a38aea54b0b4909e6a7d4edd46e4` にコミット済みです。push 前の規約テストを起動しました。成功確認後に担当 branch へ push し、#3391 を閉じる PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T143117Z_c5aff06113c2_i3391-final-prepush"]}}