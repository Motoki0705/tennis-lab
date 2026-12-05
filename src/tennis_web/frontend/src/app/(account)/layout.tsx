import { SiteHeader } from "@/components/app/site-header";

/** Sign-in and access pages: a plain header instead of the app sidebar. */
export default function AccountLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <SiteHeader />
      <main className="flex-1">{children}</main>
    </>
  );
}
