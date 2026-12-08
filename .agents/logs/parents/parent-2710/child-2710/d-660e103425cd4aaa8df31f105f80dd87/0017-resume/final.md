**S1は直射の合格基準に達しませんでした。** 7,000更新・天候箱ありでは、8光条件のうち7条件でコート面の可視率中央値が1.0でした。方位0°・高度45°は中央値0.0で、可視率0.9以上の床点は32.9%でした。負X側支柱の影は予測した方向に伸び、終端差は0.05〜0.09 mでした。 [6通りの比較表と影の測定](https://github.com/Motoki0705/tennis-lab/blob/805268df5803c98ec2c10fb09cc5df1d557472bf/knowledge/runs/run-court-weather-sun-gsir/README.md)

失敗条件の遮蔽Gaussianは箱の＋X側・上端付近に集中し、中心の中央値は `(8.99, 3.18, 8.09) m`、最大軸σは0.572 m、opacityは0.827でした。この代表位置からの影は高度45°でコート内、高度75°でコート外に落ちます。CPU近似では代表152個のうち、各カメラで16〜139個が画面内に入り、中心手前の透過率が0.5以上だったのは0〜13個でした。 [遮蔽統計とカメラ別結果](https://github.com/Motoki0705/tennis-lab/blob/805268df5803c98ec2c10fb09cc5df1d557472bf/knowledge/runs/run-court-weather-sun-gsir/caster-box-evidence.json)

**残りの本番費用は1.48〜3.19 GPU時間、中央値は1.80時間**です。累計のGPUキュー占有は2,838.07秒（0.788時間）でした。再投入は4,500・7,000更新の影を保存後にタイムアウトしました。2,000更新の支柱影はCPUで補足し、7,000更新のAOはセル数のみ確認しました。AOの計時には2,000更新時点の実測を使っています。

[Draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に反映し、`codex/parent-2710-issue-2710-sun` の HEAD `805268df5803c98ec2c10fb09cc5df1d557472bf` をpushしました。関連pytest 31件、fork側5件、push前pytest 113件が成功し、PRのCIは起動済みです。 [固定GS-IR fork `b5f4034a8eb8b8a7ee30d02e73c600d4c5fffc1a`](https://github.com/Motoki0705/GS-IR/tree/b5f4034a8eb8b8a7ee30d02e73c600d4c5fffc1a)

本番準備と32視点QAに進むには、直射の基準未達とS1の残枠0.712時間について親の判断が必要です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}