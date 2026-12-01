実装PR #3191を作成しました。PRのHEAD `7dadd4ee155b8dac0cf0c5dad1b887fd28f90ef1` でpush前の規約テスト280件が通過しました。[PR #3191](https://github.com/Motoki0705/tennis-lab/pull/3191)

pilotは8件中3件が完了し、41イベントを採用しました。一次注釈と独立監査で対応した41件中4件に差異があり、少数クラスでは `volley_backhand` が3件出ました。確認動画3本のフレーム時刻は準備台帳と全フレームで一致しています。[Tennis Hammersの確認動画](https://github.com/Motoki0705/tennis-lab/blob/33fc72accf6e3fa4a29059e1c0db003adc8b95d3/outputs/event_vlm/web-events-pilot-v1/clips/59CmAhrjqi8__3428a9d2e22f0bdd__f000005020-000005409/review.mp4)

残る5件のうち、補助値の誤りで止まった2件は、元の応答を保存し、V4の既存読込みに従って回収できるようにしました。時間切れの3件を含め、未完了工程を3並列・1工程1,500秒で再投入しました。修正HEAD `33fc72accf6e3fa4a29059e1c0db003adc8b95d3` でpytest 12件とpre-commitが成功し、push前規約テストを再実行中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T173212Z_22de26101cda_i3136-web-events-pilot-recover","20261201T173213Z_78e4260b44c8_i3136-prepush-normalization"]}}