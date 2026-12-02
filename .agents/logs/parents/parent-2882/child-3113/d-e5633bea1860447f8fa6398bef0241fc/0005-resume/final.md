`clip_013`・`clip_014`・`clip_062` の身体再構成が完了しました。544ファイルの SHA-256 と新しい T2 追跡への依存を照合し、#2742 の配置再生入口で3本とも4人分の GVHMR を読み戻せました。配置は候補 `s1-b0` です。[#2742 向け来歴目録](https://github.com/Motoki0705/tennis-lab/blob/c68b81571ceb35efc39617da7afa5b5a4ee8ba74/outputs/meiji-v6-pilot/pilot-provenance.json)

HMR2・GVHMR 段は合計191.44秒でした。全69本の推計は本数比で73.4分、フレーム数比で108.3分です。GPU ジョブの最大 VRAM は1.78 GiB、最大 RSS は2.78 GiBでした。[実測の記録](https://github.com/Motoki0705/tennis-lab/issues/3113#issuecomment-7316727678)

draft PR #3156 の HEAD は `c68b81571ceb35efc39617da7afa5b5a4ee8ba74` です。パイロットの組立、ボールとイベントの一致、v4/v5 の全件照合、再実行時の検証を CPU ジョブに登録しました。[PR #3156](https://github.com/Motoki0705/tennis-lab/pull/3156)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T155424Z_6f0fd98378dd_i3113-v6-pilot-release"]}}