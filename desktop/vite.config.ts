import react from "@vitejs/plugin-react";
import { defineConfig, searchForWorkspaceRoot } from "vite";

export default defineConfig({
  plugins: [react()],
  server: { port: 1420, strictPort: true, fs: { allow: [searchForWorkspaceRoot(".."), ".."] } },
  build: { target: "edge110" },
});
