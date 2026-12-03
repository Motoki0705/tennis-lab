# validation比較動画の目録

主checkoutからの保存先は `.worktree-outputs/parent-2743-issue-2855-primary/validation-2855/turn4-videos/`。同期4視点は元動画・検出bbox・raw player IDを表示し、3Dパネルは同じ視点でE0・E5・E6を並べる。各パネルにframe番号と出所を表示した。既存の8本と連結版を読み戻し、1920×1008、60000/1001 fps、全frameの等間隔PTSを確認済み。保管したMP4のSHA-256を記録PR作成時に再照合した。[復号の記録](turn4-videos/verification.json)

| ファイル名 | 対象 | clip内frame（両端を含む） | 窓 | SHA-256 |
|---|---|---:|---|---|
| `01-033-p5-gap.mp4` | clip_033 P5 | 333–402 | f364–371の8 frame。E0のmesh消失とE5/E6のpose補完、肩・手首、区間端の連続性。 | `6224ea884a23c6909e3cb7dbba11030f2b42cc41bd9b390de8c32507ef4bfd20` |
| `02-023-p6-turn.mp4` | clip_023 P6 | 1303–1382 | 正式な幾何参照が支持する旋回。E5/E6で向きの立ち上がり、ピーク、足の運びを比べる。 | `3e8061d44a0e1ec6df6a08dc35b8e8a367c1f976f2a29db32346580f29d2cbf7` |
| `03-023-p4-heading-improves.mp4` | clip_023 P4 | 1538–1602 | A2で円周差が下がった例。E6の回転が映像に近づくか、大きい差が残るか。 | `cc29fed50f52b241b005152704b1eb1105e165b3171ef1ad5f57394cedb32329` |
| `04-023-p4-heading-worsens.mp4` | clip_023 P4 | 1243–1307 | A2で円周差が増えた比較窓。同じplayerのE0/E5とE6を映像に照らす。 | `ffd5414ac670ca27fce8ce0a530c0424a507459696842531a904fde6e29826f1` |
| `05-012-p3-fast-change.mp4` | clip_012 P3 | 751–817 | 大きな急変。ID接戦と参照不足を伴う。E6の中間姿勢と遅れを確認。 | `def0232f865e20e1a12b331120a54786b6265dc5570551ef04990f8728ac56bb` |
| `06-012-p3-spread-change.mp4` | clip_012 P3 | 240–310 | E6の最大stepが小さくなり変化が分散した例。終点で到達する向きも比べる。 | `9bf05c18d9dbca4e158aa6baa7e632d68ca51cf6d16406e8ddef12b451aab396` |
| `07-022-p20-reappearance.mp4` | clip_022 P20 | 288–350 | 片側が観測されない先頭側の欠落。観測前の補完がなく、meshが再観測後に現れるか。 | `9ea1930d635a2b241f2bda4c99d17ff58af1302aa609d8f2c8f0576cc9b6e1d2` |
| `08-024-p1-blender-pc2.mp4` | clip_024 P1 | 198–260 | f229のPC2頂点線形補間による収縮と、E5のSMPL再生成を比較。E0内の小窓が既定PC2。 | `5750a6b907cb81185d475547e684971d1d76abd5f348ebc0b19f848a466d4339` |

同じディレクトリに連結版 `all-windows.mp4`（544 frame、SHA-256 `ca1a4258dbc5bcd3aa57bde54498095f11921c580bf808577be39a82020c91fc`）と代表静止画がある。保存規約に従い、Gitには目録・復号の記録・実行コードを置いた。動画本体は上の永続出力にある。[成果物の保存基準](../../docs/artifacts-and-maintenance.md#run成果物の保存基準)
