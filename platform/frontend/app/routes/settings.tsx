import { redirect } from "react-router";

// Settings moved into Connections: AI model providers sit next to databases.
export function loader() {
  return redirect("/connections");
}

export default function Settings() {
  return null;
}
