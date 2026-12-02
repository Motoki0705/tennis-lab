Web部分版258クリップから、train 2,446件・val 608件・test 460件の短窓を生成しました。クラス分布は固定注釈版とsplit別に一致し、試験生成した10窓は全件版と候補・時刻・MP4のSHA-256が一致しました。

回帰テストは不足していた依存を既存overlayで補って再投入しました。可変PTSの再現検証も、採用候補がある実クリップを選び直して再投入しました。統合版の生成・隔離検査・4モデルの実token計測と合わせ、3ジョブとも共有資源枠の空きを待っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T114026Z_975aa76bcbce_i3144-assemble-verify-measure","20261202T114124Z_1f1633de1781_i3144-event-vlm-regression-overlay","20261202T114124Z_60b1a3597deb_i3144-reproduce-vfr-accepted-clip"]}}