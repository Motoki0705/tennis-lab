**A3の欠損16交点を横切った影の暗側309画素は、直射QA v2の分類で実在側11.65%（36画素）、偽側88.35%（273画素）でした。** 偽側の内訳は床の自己遮蔽272画素、浮遊成分1画素です。

影境界が交差しても対応できたA3の35交点では、偽側が77.97%でした。実際に編集した暗側に絞ると、欠損群は236/256画素、対応群は268/268画素が偽側でした。A1の欠損群では、実在側が61/64画素でした。測定対象は白線を横切る境界です。 [55交点の内訳](https://github.com/Motoki0705/tennis-lab/blob/b64807b24bbf824dbb16f35333f7640643fee652/knowledge/runs/run-court-weather-sun-gsir/stripe-shadow-caster-evidence.json) · [欠損16点の拡大図](https://github.com/Motoki0705/tennis-lab/blob/b64807b24bbf824dbb16f35333f7640643fee652/knowledge/runs/run-court-weather-sun-gsir/figures/a3-missing-stripe-shadow-classes-publication.png)

- `codex/parent-2710-issue-2710-sun` の `b64807b24bbf824dbb16f35333f7640643fee652` をpushし、下書きPRを更新しました。CPUテスト37件とpre-push規約テスト113件が合格しました。CIとKnowledge libraryは起動済みで、ラベル付けは起動時に失敗しました。旧A3比較図は保存上限に合わせて固定コミットへの参照に切り替えました。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) · [ラベル付けの実行記録](https://github.com/Motoki0705/tennis-lab/actions/runs/47464877611)
- 追跡した2,362画素の可視率は採点時の保存値と一致しました。追加GPUキュー占有は53.16秒、S1累計は2.236時間です。A1採用時の1,024枚生成は0.27〜1.03時間の参考見積もりです。 [GS-IRの固定コミット](https://github.com/Motoki0705/GS-IR/commit/b1dc36465591fe31dd198057c34c0465100ed90e)

本番生成は未投入です。A3の幾何QA不合格と今回の遮蔽分類を踏まえ、S1の採用方式とQA上の扱いの判断を親に返します。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}