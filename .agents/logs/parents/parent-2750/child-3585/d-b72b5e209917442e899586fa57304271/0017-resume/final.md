再開検証は LSF 3586 で完了しました。更新2〜5の loss、学習率、例数、token 数は連続実行と一致し、更新5の LoRA 重みと、optimizer・scheduler・乱数を含む `state.pt` はバイト一致しました。adapter 設定の差は対象モジュールの列挙順だけでした。A100 の確保は443秒で、更新5の checkpoint は Drive と照合済みです。 [再開検証と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7441804189)

検証済みの更新5から残り625更新を続ける本番 run `20261205T170133Z-a3d1` の投入・監視を起動しました。全3 epoch、各 epoch 末の checkpoint 保存、1ジョブの上限12時間で実行します。LSF ID は発行待ちです。実行 HEAD は `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` です。 [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T170131Z_1ea2069d953b_i3585-m2-a1-production"]}}