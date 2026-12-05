import { AppShell } from "@/components/app/app-shell";
import { AppSidebar } from "@/components/app/app-sidebar";
import { authRequired } from "@/lib/data/settings";

export default function MatchesLayout({ children }: LayoutProps<"/matches">) {
  const protectedContent = authRequired();
  const shell = (
    <AppShell sidebar={<AppSidebar />} protectedContent={protectedContent}>
      {children}
    </AppShell>
  );
  return protectedContent ? <div className="contents" data-protected-match>{shell}</div> : shell;
}
