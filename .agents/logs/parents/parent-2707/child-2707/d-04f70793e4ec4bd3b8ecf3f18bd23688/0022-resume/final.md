**Major 1** は、028/cam3（1,288フレーム）と004/cam3（586フレーム）で接続を確認しました。TAQのdecoder＋標準追跡とnative IDの両経路が、保存・再読込、選手選別、選別後のCOCO17出力まで通りました。overlayを目視し、2件のreceipt・動画・218配列のSHA-256を照合しました。 [接続結果](https://github.com/Motoki0705/tennis-lab/blob/13f171f2c1ab84745179af34d2b173fbbe9380da/knowledge/runs/run-meiji-temporal-detr-detection/TENNIS_SCENE.md)

| 区間 | 選別グループ数（標準[local path]） | 交差の2人に独立boxが対応した点 |
| --- | ---: | ---: |
| 028/cam3 | 4／2／2 | 3／8／8点（13点中） |
| 004/cam3 | 5／1／1 | 2／0／0点（13点中） |

**Major 2** は、固定CSV96行を使い、元コミットが存在しないGit環境から再採点できました。保存済みJSONとバイト単位で一致しました。

mainの `47593f914101d0d3266cf0983eb0c24bb27f79a8` を取り込みました。ノード番号13に重複はありません。対象テスト40件とpre-commitが成功し、取り込み途中のHEADでも `kg_validate --check-summary --base-ref origin/main` が853ノード、エラー・警告0件で通りました。

最終HEAD `13f171f2c1ab84745179af34d2b173fbbe9380da` の再採点とpush前検証を登録済みです。結果確認後にpush、CPU CI起動、[PR #3291](https://github.com/Motoki0705/tennis-lab/pull/3291) の本文更新へ進みます。4視点の人物対応から3D再構成までの効果は未検証です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T032927Z_93307ac2cce5_temporal-major-final-prepush"]}}