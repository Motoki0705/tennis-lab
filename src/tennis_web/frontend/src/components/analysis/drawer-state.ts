/** What the video drawer shows: one point (and shot), or a list of them to step through. */
export interface DrawerItem {
  pointId: string;
  shotId: string | null;
}

export interface DrawerList {
  title: string;
  items: DrawerItem[];
}

export type DrawerTarget =
  | { kind: "point"; pointId: string; shotId: string | null; list?: DrawerList }
  | { kind: "list"; list: DrawerList };

export type OpenDrawer = (target: DrawerTarget) => void;
