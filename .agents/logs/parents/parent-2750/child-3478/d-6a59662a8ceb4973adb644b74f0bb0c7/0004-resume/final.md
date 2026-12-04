M5 は meiji-ia の A100 で4件のスモークを通過しました。全件が停止 ID `248046` で終了し、無意味な反復や特殊トークンの残留はありませんでした。厳格採点では、JSON を囲むコードフェンスにより4件とも `parse_error` でした。生出力と指標の SHA-256 を Drive 上でも照合しました。 [Draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

vLLM `0.1.dev26393+gf247de72b`、CUDA 13.2.1、BF16、CPU Engram の構成で、評価側のピーク VRAM は **79,555 MiB** でした。起動は971.27秒で、重み読み込みは806.10秒、KV の確保とウォームアップは114.51秒でした。CPU に配置した Engram は38.15 GiBで、配置単独の所要時間は未計測です。

LSF 3513 は、評価完了後も rootless Podman の pause プロセスが残り、GPU 枠を約55分保持しました。M5 専用の起動手順に、専用の pause プロセスを停止し、停止を確認できなければエラーにする処理を入れました。CPU キューの LSF 3527 は、コンテナ終了値0と42の両方で後始末を確認し、約3秒で `DONE` になりました。同じ欠陥は rootless Podman を使う他の LSF 手順でも起こり得ます。

マージ後の HEAD `f6a6814127a1e9078929cc149a2cf580ae279c89` で、非思考・自由生成の64件を **LSF 3528** に投入しました。現在 `PEND` です。評価完了から5分経っても枠が解放されなければ、自分のジョブを `bkill` して記録する監視を起動済みです。継続時に `bjobs` の終了状態、Drive の最終保存、候補順、`run_request.json` の重み SHA-256 を照合します。残り3条件はこの確認後に進めます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T083236Z_663906ed6ae1_m5-3478-free-off-64-lsf3528"]}}