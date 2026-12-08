#2710 の S2（R3DG）は、CUDA 13 環境で解析用fixtureとB00の4視点smokeを通過しました。本番に必要な残り時間は **2.67〜4.01 GPU時間**と見積もり、S2の割当1.5 GPU時間を超えています。

- BVHの境界ボックス公開時の同期を修正し、旧visibilityキャッシュを無効化しました。同じB00チェックポイントからキャッシュなしで2回bakeし、13,914,048件のvisibility値と出力4ファイルのSHA-256が一致しました。
- B00でgeometry学習の再開、geometryを固定した材質学習、固定4視点の描画を確認しました。失敗・再試行を含むキュー占有は0.126 GPU時間、計測時のGPUメモリ最大は2.39 GiBでした。本番密度でのピークは未計測です。
- ローカル対象テストは追加4件を含む8件、push前の規約テストは113件が通過しました。PRのCI判定は親側に引き継ぎます。

`codex/parent-2710-issue-2710-r3dg` の完全HEADは `3f9ebe49a358e6bc281a18e17d6307783d693645` です。実装、再現手順、計測結果を共有しました。[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [実験記録](https://github.com/Motoki0705/tennis-lab/blob/3f9ebe49a358e6bc281a18e17d6307783d693645/knowledge/runs/run-court-weather-sun-r3dg/README.md) · [R3DG forkの固定コミット](https://github.com/Motoki0705/Relightable3DGaussian/commit/f8bb9c00bb7cafe96cf3b76fa71ad4938be5443f)

本番学習、32視点の正式QA、1,024枚の生成は未投入です。全方式の生成予算を踏まえ、S2の割当を見直すか、本番投入を保留するかの判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}