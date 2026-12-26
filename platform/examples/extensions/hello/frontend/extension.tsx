import { Hand } from "lucide-react";

import { Badge } from "~/components/ui/badge";
import type { StudioExtension } from "~/lib/extensions";

const extension: StudioExtension = {
  name: "hello",
  nav: [{ to: "/hello", label: "Hello", icon: Hand }],
  slots: {
    "run.actions": ({ status }) => status === "complete" ? <Badge variant="success">Hello from an extension</Badge> : null,
  },
};

export default extension;
