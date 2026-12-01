実装 [PR #3038](https://github.com/Motoki0705/tennis-lab/pull/3038) と記録 [PR #3039](https://github.com/Motoki0705/tennis-lab/pull/3039) を、`main` 向けの ready PR として作成しました。実装 PR に `Closes #3033` と記録 PR への参照を入れました。両 PR の CI は起動済みです。

| PR | HEAD |
|---|---|
| 実装 #3038 | `cce57c999a86a401e8cebe61b24c6bef1a9cdeb4` |
| 記録 #3039（knowledge ノード163） | `674f445bd2c3d316eed6edcc423cd57255aa8fd7` |

### ミューテーション検証

各変更を単独で適用し、補強後は **25件すべて**で対応するテストが失敗しました。補強前に通ってしまった13件をカバーするため、テストを10件追加し、既存の欠測テストにも分母を区別する入力を加えました。

| 一時的に変えた条件 | 検出 |
|---|---:|
| 全フレーム数を分母にする、端数を偶数丸めする、重複抽出を許す | 3/3 |
| 窓の左端・右端を除く、クリップ先頭・末尾での切り詰めを外す | 4/4 |
| 直前・直後の欠測にイベント中心を含める、適格判定の必要観測数を1フレーム減らす | 3/3 |
| 無効な注釈を復活させる、注釈の補間点を実観測に含める | 2/2 |
| 利用可能マスクを上書きする、ガウス誤差を補間点にも加える | 2/2 |
| ガウス乱数をフレーム間で使い回す、外れ値方向の正規化を外す | 2/2 |
| 記録側で検出器の補間点を実観測に含める | 1/1 |
| 乱数キーから seed・クリップ番号・stream をそれぞれ外す | 3/3 |
| 一様欠測・イベント前後・ランダム位置・ガウス・外れ値の stream 番号を取り違える | 5/5 |

`degradation.py` と `conditions.py` を元の Git blob とバイト単位で照合しました。復元後の関連 pytest は **109件成功（7.23秒）**。Ruff、mypy、pre-commit も通過しました。

### 記録 PR の実行証拠

上記の両 HEAD を使い、実装 checkout から次を実行しました。

```bash
TENNIS_REPO="$PWD" BASELINE_TRACK="$baseline_track" SCORE_020_TRACK="$score_020_track" \
  PAIR_020_TEMPORAL_TRACK="$pair_020_temporal_track" C9_EVIDENCE="$c9_output" \
  S3_EXPORT="$s3_export" OUT=outputs/i3033-auto-ball-degradation-pr-v4 \
  bash "$record_checkout/knowledge/runs/run-i3033-auto-ball-degradation/repro.sh" --workers 4
```

終了値は0でした。116条件・6,728組を CPU で再生し、採点348行、被覆3,132行、クリップ別の証拠が計測時の出力とバイト単位で一致しました。`kg_validate --check-summary --base-ref origin/main` は824ノードでエラー・警告0件、`kg_repro_paths` は678参照で欠落・検証不能0件でした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}