import { NavLink } from "react-router-dom";
import AppRoutes from "./routes";

export default function App() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-title">Policy RAG v1</span>
          <span className="brand-sub">Policy Retriever + Cite</span>
        </div>
        <nav className="nav-links">
          <NavLink to="/" end>
            Chat
          </NavLink>
          <NavLink to="/debug">Debug</NavLink>
        </nav>
      </header>
      <main className="app-main">
        <AppRoutes />
      </main>
    </div>
  );
}
