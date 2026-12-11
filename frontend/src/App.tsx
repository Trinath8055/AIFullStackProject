import { BrowserRouter, Route, Routes } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { AppShell } from "./components/layout/AppShell";
import { AppStatusProvider } from "./context/AppStatusContext";
import { ConversationsProvider } from "./context/ConversationsContext";
import { PreferencesProvider } from "./context/PreferencesContext";
import { ToastProvider } from "./context/ToastContext";
import { ChatPage } from "./pages/ChatPage";
import { HistoryPage } from "./pages/HistoryPage";
import { ModelsPage } from "./pages/ModelsPage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { OverviewPage } from "./pages/OverviewPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SystemPage } from "./pages/SystemPage";

const basename = import.meta.env.BASE_URL.replace(/\/$/, "");

export function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter basename={basename || "/"}>
        <ToastProvider>
          <PreferencesProvider>
            <ConversationsProvider>
              <AppStatusProvider>
                <Routes>
                  <Route element={<AppShell />}>
                    <Route index element={<OverviewPage />} />
                    <Route
                      path="chat/:conversationId?"
                      element={<ChatPage />}
                    />
                    <Route path="history" element={<HistoryPage />} />
                    <Route path="models" element={<ModelsPage />} />
                    <Route path="system" element={<SystemPage />} />
                    <Route path="settings" element={<SettingsPage />} />
                    <Route path="*" element={<NotFoundPage />} />
                  </Route>
                </Routes>
              </AppStatusProvider>
            </ConversationsProvider>
          </PreferencesProvider>
        </ToastProvider>
      </BrowserRouter>
    </ErrorBoundary>
  );
}
