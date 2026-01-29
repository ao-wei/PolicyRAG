import { Route, Routes } from "react-router-dom";
import ChatPage from "./pages/ChatPage";
import DebugPage from "./pages/DebugPage";

export default function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<ChatPage />} />
      <Route path="/debug" element={<DebugPage />} />
    </Routes>
  );
}
