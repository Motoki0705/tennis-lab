正式レビュー round 1 の4件を修正し、既存のready PRへpushしました。修正コミットは `d8c893a5e85c1636642affa1a3e69d56879642e5`、mainの可変PTS対応を統合した新HEADは `6ac7fb07a430d5a66df60ae7bdd31096e78693a9` です。[実装PR #3244](https://github.com/Motoki0705/tennis-lab/pull/3244)

- 固定train窓から共有シートを再描画し、長窓の差し替えとval/test由来のキャッシュを拒否します。
- 試行台帳の保存前に中断した完了応答を、依頼と完了イベントを照合して同じ試行IDで回収します。
- 採用教師を生成・独立監査の応答に結び付け、本文や `label_conditioned` の改変を検出します。
- 公開CLIをV4短窓v2の固定40候補に限定し、保存済みpilotの再構築と検証を提供します。

保存済み応答から再構築し、公開先で**40候補・22教師・113試行**を照合しました。教師本文・試行台帳・費用集計は新旧でバイト一致しました。保存応答と採用来歴の追加により、manifestのSHA-256が更新されました。[公開manifest](https://github.com/Motoki0705/tennis-lab/blob/6ac7fb07a430d5a66df60ae7bdd31096e78693a9/data/event_vlm/meiji-v4-teachers-v1/pilot/manifest.json)

- 旧 `9e2fb68c4c152b203bc77a63d7a57e402eadfcafeb2ffc29d1e647d85bb78e40`
- 新 `499db5885181260a488b9082e2656a9c109e5fc0c99be9db85e43e03107f2c3f`

関連pytest 52件、pre-commit、push前規約テスト292件が通過しました。規約テスト入口の所要は455.41秒で、新HEADのPR CIは実行中です。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46853991876)

pilotで終了した判断と新しいmanifestは、記録HEAD `efd56c977e8412087d87028cd09adda7e4ab13d0` に反映しました。[記録PR #3247](https://github.com/Motoki0705/tennis-lab/pull/3247)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}