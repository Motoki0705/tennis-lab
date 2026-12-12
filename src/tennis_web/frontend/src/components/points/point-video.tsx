"use client";

import { useMatchHref } from "@/components/match/match-link";
import { Film } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import type { components } from "@/lib/contract/openapi.generated";

type Playback = Pick<components["schemas"]["PointPlayback"], "videoAvailable" | "url" | "expiresAt">;
type Status = "idle" | "loading" | "missing" | "failed" | "stale" | "offline";

const messages: Record<Status, string> = {
  idle: "このポイントの映像を再生できます。",
  loading: "映像を読み込んでいます。",
  missing: "このポイントの映像は利用できません。",
  failed: "映像を再生できませんでした。再試行すると新しい再生リンクを取得します。",
  stale: "集計が更新されたら、映像の読み込みを再試行してください。",
  offline: "映像の配信元に接続できません。接続が戻ってから再試行してください。",
};

export function PointVideo({ matchId, pointId, available }: { matchId: string; pointId: string; available: boolean }) {
  const matchHref = useMatchHref();
  const [status, setStatus] = useState<Status>("idle");
  const [url, setUrl] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);

  useEffect(() => () => request.current?.abort(), []);

  async function loadVideo() {
    const controller = new AbortController();
    request.current?.abort();
    request.current = controller;
    setStatus("loading");
    try {
      const response = await fetch(matchHref(`/api/matches/${encodeURIComponent(matchId)}/points/${encodeURIComponent(pointId)}/media`), {
        cache: "no-store", redirect: "error", signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if ([401, 403, 404].includes(response.status)) setStatus("missing");
      else if (response.status === 409) setStatus("stale");
      else if (response.status === 503) setStatus("offline");
      else if (!response.ok) setStatus("failed");
      else {
        const playback: Playback = await response.json();
        if (controller.signal.aborted) return;
        if (playback.videoAvailable && playback.url) setUrl(playback.url);
        else setStatus("missing");
      }
    } catch {
      if (!controller.signal.aborted) setStatus("failed");
    }
  }

  if (available && url) {
    return (
      <video
        aria-label="ポイントの映像"
        className="aspect-video w-full rounded-xl bg-neutral-900"
        src={url}
        controls
        playsInline
        preload="metadata"
        onError={() => { setUrl(null); setStatus("failed"); }}
      />
    );
  }
  return (
    <div className="grid aspect-video place-items-center rounded-xl bg-neutral-900 text-center text-neutral-300">
      <div className="flex flex-col items-center gap-2 px-6">
        <Film className="size-7 opacity-70" aria-hidden />
        <p role="status" className="text-sm">{available ? messages[status] : "このポイントの映像はありません"}</p>
        {available && status !== "missing" && (
          <Button type="button" variant="secondary" disabled={status === "loading"} onClick={loadVideo}>
            {status === "idle" || status === "loading" ? "映像を読み込む" : "映像を再試行"}
          </Button>
        )}
      </div>
    </div>
  );
}
