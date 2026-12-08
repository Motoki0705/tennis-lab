標準APIで変換前の依存鎖を確認し、変換前から参照されていない世代は0件でした。今回の付け替えで参照が外れた2,484パスと、実行時ロック69件を除く候補を組み立てています。新規書き込みの見積もりは189,531,891バイトで、上限の1 GB以内です。

試験データで置換・追加・取り除きの適用と復旧を往復し、関連pytest 33件に合格しました。最新のmainは作業ブランチに取り込み済みです。再開後は候補の目録と69クリップの検証結果を確認し、分析DB・Web、学習準備、実データのdry-runを照合して #4004 を更新します。 [#3992の作業経過](https://github.com/Motoki0705/tennis-lab/issues/3992#issuecomment-7514642734)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T104511Z_e9da24d255ad_i3992-active-generation-stage"]},"pr":4004,"head":"de56e18eecb0ff515befaa42d908bc11ec2dfa80","verification":[{"status":"passed","summary":"変換前の依存鎖を監査し、参照されていない世代は0件"},{"status":"passed","summary":"手元の修正で置換・追加・取り除きの適用と復旧を含む関連pytest 33件に合格"}]}