HEAD `bf3a4c06000b0926d03ff52769d4b2ba838100d4` で、`clip_027`・`clip_037` の標準・多視点を1・4ワーカーで比較する共有GPU jobを登録しました。両条件のstoreは新規です。標準の入力ハッシュと、多視点で共用する保存済みボール・候補・追跡の参照を照合しました。

完了後に、solverの指定2フィールドだけを正規化して成果物を比較します。実バッチの組、wall、ピークRSS・VRAM、GPU使用率も集計します。 [入力条件と投入記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7368765838)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203724357456896544_2026-12-03T05-27-22-543103455Z_1704530_i3300-cold-clip-parity-v1.job"]}}