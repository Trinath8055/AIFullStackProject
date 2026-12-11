import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { getLLMConfig, getSystemStatus } from "../lib/api";
import type { LLMConfig, SystemStatus } from "../types/api";

interface AppStatusContextValue {
  status: SystemStatus | null;
  llmConfig: LLMConfig | null;
  apiReachable: boolean;
  loading: boolean;
  refresh: () => void;
}

const AppStatusContext = createContext<AppStatusContextValue | null>(null);

export function AppStatusProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [llmConfig, setLlmConfig] = useState<LLMConfig | null>(null);
  const [apiReachable, setApiReachable] = useState(true);
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);

    Promise.allSettled([
      getSystemStatus(controller.signal),
      getLLMConfig(controller.signal),
    ]).then(([statusResult, configResult]) => {
      if (!active) {
        return;
      }
      if (statusResult.status === "fulfilled") {
        setStatus(statusResult.value);
        setApiReachable(true);
      } else {
        setApiReachable(false);
      }
      if (configResult.status === "fulfilled") {
        setLlmConfig(configResult.value);
        setApiReachable(true);
      }
      setLoading(false);
    });

    return () => {
      active = false;
      controller.abort();
    };
  }, [revision]);

  useEffect(() => {
    const interval = window.setInterval(() => {
      if (document.visibilityState !== "visible") {
        return;
      }
      getSystemStatus()
        .then((result) => {
          setStatus(result);
          setApiReachable(true);
        })
        .catch(() => {
          setApiReachable(false);
        });
    }, 45000);
    return () => window.clearInterval(interval);
  }, []);

  const refresh = useCallback(() => {
    setRevision((current) => current + 1);
  }, []);

  const value = useMemo(
    () => ({ status, llmConfig, apiReachable, loading, refresh }),
    [status, llmConfig, apiReachable, loading, refresh],
  );

  return (
    <AppStatusContext.Provider value={value}>
      {children}
    </AppStatusContext.Provider>
  );
}

export function useAppStatus(): AppStatusContextValue {
  const value = useContext(AppStatusContext);
  if (!value) {
    throw new Error("useAppStatus must be used inside AppStatusProvider");
  }
  return value;
}
