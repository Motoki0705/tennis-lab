import { SiteHeader } from "@/components/app/site-header";
import { CourtBackdrop } from "@/components/court/court-backdrop";

/** Sign-in and access pages: a plain header instead of the app sidebar. */
export default function AccountLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <SiteHeader />
      <main className="relative isolate flex-1 overflow-hidden">
        <CourtBackdrop className="-z-10" />
        {children}
      </main>
    </>
  );
}
