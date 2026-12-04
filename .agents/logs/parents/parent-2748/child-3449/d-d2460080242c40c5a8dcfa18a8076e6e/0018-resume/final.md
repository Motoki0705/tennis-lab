#3449の実装と測定記録をpushし、ready PRを作成しました。

- 実装PRのHEADは `7c503c2ed7b63f21885639d65a926762375ff70d` です。 [PR #3461](https://github.com/Motoki0705/tennis-lab/pull/3461)
- 記録PRのHEADは `9d86aead7c36f20258a8c6f0efcf6a559ac94139` です。比較表・図・編集台帳を収録し、実装PRを比較元にしています。 [PR #3462](https://github.com/Motoki0705/tennis-lab/pull/3462)

開発では、全試合DPがB1の2D位置誤差とB2の2D欠測でC15より強い水準まで通過しました。凍結後にtest 11本を一度だけ採点し、確認したB1・B2・B4は両方式とも通過、B5・E1・E4は最弱の確認水準から両方式とも未達でした。E2は適用不能です。採点できた勝者エンドと得点後スコアの誤確定は0件でした。比較は明治V6の同じ1試合に限ります。 [比較結果](https://github.com/Motoki0705/tennis-lab/blob/9d86aead7c36f20258a8c6f0efcf6a559ac94139/knowledge/runs/run-i3449-sequence-error-propagation/results.md)

関連回帰64件とpush前規約テスト287件・188件が通過し、記録25ファイルの再生成結果も一致しました。累積壁時計は6,574.073秒、DBの最大合計は1,906,321,458 Bでした。両PRのCI起動を確認し、統合レビューとマージを親に引き継ぎます。 [実装CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47210144258) · [記録CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47210297535)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}