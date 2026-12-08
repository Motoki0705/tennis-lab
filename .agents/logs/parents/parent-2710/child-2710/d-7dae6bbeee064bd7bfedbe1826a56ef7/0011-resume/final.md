W1の雨5段・霧7段を凍結16視点で計測し、96枚のJPEGと粒子層を照合しました。表・図・実行証拠を [draft PR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) に追記し、`codex/parent-2710-issue-2710-weather` の HEAD `a9812893b62f79ddd0b1a4a938f7d876eb5f2609` をpushしました。

- **霧**の10–20 mでは、コート面の減衰中央値が0.045〜0.991となり、指定範囲の約0.05〜0.6を覆いました。交点は最初の5段で20/20、50,000粒で4/20、100,000粒で0/20でした。**雨**は全5段で22/22でした。 [段別の表と図](https://github.com/Motoki0705/tennis-lab/blob/a9812893b62f79ddd0b1a4a938f7d876eb5f2609/knowledge/runs/run-court-weather-sun-weatheredit/README.md#段階校正)
- **GPU占有**は今回67.55秒、先行smoke込みで177.76秒（0.0494 GPU時間）。30分の配分残りは**27分02.24秒**です。今回のGPU総使用量の観測最大は1,423 MiB、vendor RSSは886.7 MiBでした。本番1,024枚の描画・JPEG化は起動の見積もり込みで0.050〜0.078 GPU時間。共有proxy作成と正式QAの費用は未計測です。 [費用の図](https://github.com/Motoki0705/tennis-lab/blob/a9812893b62f79ddd0b1a4a938f7d876eb5f2609/knowledge/runs/run-court-weather-sun-weatheredit/ladder-costs.png)
- CPUテスト36件とpush前の規約テスト113件が成功し、集計JSONと図2点を同一HEADで再生成して一致を確認しました。PR CIは起動済みです。 [WeatherEdit forkの固定commit `abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a`](https://github.com/Motoki0705/WeatherEdit/commit/abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a)

今回の計測は診断用のコート床面proxyを使用しました。弱・中の確定と正式32視点QAは、W2の強度分布と固定meshを受領した後に統合担当が判断します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}