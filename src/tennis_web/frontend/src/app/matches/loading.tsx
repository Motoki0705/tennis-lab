/** Shown while the screen beside the sidebar loads. A match has its own, in the shape of its page. */
export default function MatchesLoading() {
  return (
    <div className="grid min-h-[50svh] place-items-center">
      <p role="status" className="text-sm text-muted-foreground">読み込んでいます</p>
    </div>
  );
}
