/** Logo mark and name, shared by the site header and the app sidebar. */
export function BrandMark() {
  return (
    <>
      <span aria-hidden className="grid size-7 shrink-0 place-items-center rounded-lg bg-court-surface text-white">
        <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="12" cy="12" r="9" />
          <path d="M5.6 5.6c3.2 3.2 3.2 9.6 0 12.8M18.4 5.6c-3.2 3.2-3.2 9.6 0 12.8" />
        </svg>
      </span>
      <span>Tennis Lab</span>
    </>
  );
}
