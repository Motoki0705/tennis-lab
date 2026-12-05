項目9を合意記録8の範囲で実装し、版番号のない SceneResult の読込・検証を削除しました。既存の3項目と合わせた HEAD は `b59d13c7a665c432a86cad30ff4f9112efbfbd66` です。 [合意記録8](https://github.com/Motoki0705/tennis-lab/issues/3524#issuecomment-7437825158)

固定 V6 の `clip_000` で、`gvhmr_aligned_*` を含む v2・v4 descriptor の型付き読込と、固定 index 経由の v5 archive の読込を各356フレームで確認しました。対象回帰412件、描画・SLCSの44件、pre-commitが通りました。

analytics、archive利用側の回帰、prepushをローカルジョブに投入しました。結果を照合してから同じbranchをpushし、ready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T122739Z_8623c1b34a6f_issue-3579-final-analytics","20261205T122739Z_fe54f0f9de23_issue-3579-archive-consumers","20261205T122739Z_d2875c1b62d2_issue-3579-final-prepush"]}}