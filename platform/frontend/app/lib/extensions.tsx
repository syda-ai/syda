import type { ComponentType } from "react";

/**
 * Studio extensions (UI). Every app/extensions/<name>/extension.tsx is built in;
 * see platform/EXTENSIONS.md. Without any extension these are all empty.
 */

/** Props each slot passes to the components extensions put there. */
export type SlotProps = {
  /** End of the Connections page, after Databases. */
  "connections.end": object;
  /** Next to a run's Download button. */
  "run.actions": { jobId: string; status: string; filesAvailable: boolean };
};
export type SlotName = keyof SlotProps;

export type ExtensionNavItem = {
  to: string;
  label: string;
  icon?: ComponentType<{ className?: string }>;
};

export type StudioExtension = {
  name: string;
  /** Sidebar links, shown under Connections. */
  nav?: ExtensionNavItem[];
  slots?: { [Name in SlotName]?: ComponentType<SlotProps[Name]> };
};

const modules = import.meta.glob<{ default: StudioExtension }>("../extensions/*/extension.tsx", { eager: true });

export const extensions: StudioExtension[] = Object.values(modules)
  .map((module) => module.default)
  .sort((a, b) => a.name.localeCompare(b.name));

export const extensionNav: ExtensionNavItem[] = extensions.flatMap((extension) => extension.nav ?? []);

/** Renders what extensions put in a slot; nothing when none did. */
export function ExtensionSlot<Name extends SlotName>({ name, ...props }: { name: Name } & SlotProps[Name]) {
  return <>{extensions.map((extension) => {
    const Component = extension.slots?.[name] as ComponentType<SlotProps[Name]> | undefined;
    return Component ? <Component key={extension.name} {...(props as unknown as SlotProps[Name])} /> : null;
  })}</>;
}
