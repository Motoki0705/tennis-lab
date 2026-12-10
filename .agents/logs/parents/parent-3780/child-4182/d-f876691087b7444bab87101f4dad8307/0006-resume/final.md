4種類の注釈を元映像に照合し、3クリップすべてで映像ハッシュ、カメラ、フレーム定義が一致しました。2視点以上で有効な位置があるフレーム数も、`gpt-6.2-sol` は263／540／972、`gpt-6.1-terra` は263／540／976で、#4181 の報告値と一致しました。

PR #4195 の HEAD `49fca1d8c3eb5a8bf16e19acff4becd5593467ef` で、`outputs/issue-4182/four-source-49fca1d8c/` への生成を開始しました。完了後に12本を復号し、形式・容量・フレーム数と比較表を照合します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T081107Z_b5eb1cd22da9_issue-4182-four-source-videos"]},"pr":4195,"head":"49fca1d8c3eb5a8bf16e19acff4becd5593467ef","verification":[{"status":"passed","summary":"4種類の3クリップの注釈を読み込み、映像ハッシュとフレーム定義を照合。2視点以上の有効位置数は#4181の報告値と一致"},{"status":"not_run","summary":"動画12本と比較表は独立ジョブで生成中。完了後に全動画の復号と比較表の照合を実施"}]}