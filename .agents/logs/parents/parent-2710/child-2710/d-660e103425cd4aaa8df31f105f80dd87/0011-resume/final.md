GPU上でcheckpointを読み込み、2更新目まで実行できました。撮影順・乱数・Adamの更新数は一致しました。別初期化の連続実行との差は、回転パラメータで最大0.003991、世界共分散で相対0.0042%、lossで約3×10⁻⁸でした。

fixtureを同じ保存点から分岐させ、読込直後のテンソルとAdam状態は完全一致、更新後は共分散と損失を検査するよう修正しました。fixtureが通った場合に実B00の短時間計測へ進むジョブを登録しました。終了した4件のGPUキュー占有は累計約134秒です。

pre-push 113件が通過し、HEAD `30245d51ca506123212474e758166bf72fe65f3c` を反映しました。 [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) · [GS-IR固定commit](https://github.com/Motoki0705/GS-IR/tree/0bc06d593a15ab410ef8844f79de99251e1c5ca5)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203808934105804471_2026-12-02T05-57-45-894195528Z_3604802_i2710-gsir-fixture-b00.job"]}}