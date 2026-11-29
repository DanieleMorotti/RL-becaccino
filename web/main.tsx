import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import LocalAgentApp from "./LocalAgentApp";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <LocalAgentApp />
  </StrictMode>,
);
