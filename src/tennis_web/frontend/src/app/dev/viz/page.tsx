import { CourtView } from "@/components/viz3d/court-view";

export default function VizCourtPage() {
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_20rem]">
      <section className="flex flex-col gap-3" aria-labelledby="court-heading">
        <h2 id="court-heading" className="text-lg font-semibold">
          コートと視点
        </h2>
        <CourtView title="3Dのコートと座標軸" showAxes showPerf />
      </section>
      <aside className="flex flex-col gap-3 text-sm">
        <h2 className="text-lg font-semibold">座標系</h2>
        <p className="text-muted-foreground">
          部品はすべて、試合ごとにそろえたコートの座標（メートル）で受け取ります。APIの <code>court_pair_a_negative_y</code> と同じです。
        </p>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5">
          <dt className="font-medium">原点</dt>
          <dd className="text-muted-foreground">ネットの中央、地面の高さ</dd>
          <dt className="font-medium">y</dt>
          <dd className="text-muted-foreground">ネットが0。ペアA側が負、ペアB側が正（ベースラインは ±11.885）</dd>
          <dt className="font-medium">x</dt>
          <dd className="text-muted-foreground">ペアAがネットを向いたときの右が正（ダブルスのサイドラインは ±5.485）</dd>
          <dt className="font-medium">z</dt>
          <dd className="text-muted-foreground">地面からの高さ。ネットは1.07</dd>
          <dt className="font-medium">軌道</dt>
          <dd className="text-muted-foreground">打点からの秒 t をつけた [t, x, y, z] の点列。欠測をはさむ区間は結ばない</dd>
        </dl>
        <p className="text-muted-foreground">
          エンドの入れ替えはデータ側でそろえるので、部品は向きを気にしません。視点のボタンは「A側の後ろ」「B側の後ろ」「真上（Aが下）」「横」です。
        </p>
      </aside>
    </div>
  );
}
