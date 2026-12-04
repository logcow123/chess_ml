import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: run the API with `uvicorn app.backend.main:app --reload` (port 8000) and `npm run dev` here.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
