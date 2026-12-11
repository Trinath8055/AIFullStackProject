import { useCallback, useEffect, useState } from "react";
import { ApiError } from "../lib/api";

interface ResourceState<T> {
  data: T | null;
  loading: boolean;
  error: ApiError | null;
}

function toApiError(error: unknown): ApiError {
  if (error instanceof ApiError) {
    return error;
  }
  return new ApiError(
    "Something went wrong while loading this view.",
    0,
    "unexpected_error",
  );
}

export function useApiResource<T>(
  loader: (signal: AbortSignal) => Promise<T>,
  dependencies: unknown[],
): ResourceState<T> & { refresh: () => void } {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);
    setError(null);
    loader(controller.signal)
      .then((result) => {
        if (!active) {
          return;
        }
        setData(result);
      })
      .catch((caught: unknown) => {
        if (!active) {
          return;
        }
        if (caught instanceof DOMException && caught.name === "AbortError") {
          return;
        }
        setError(toApiError(caught));
      })
      .finally(() => {
        if (active) {
          setLoading(false);
        }
      });
    return () => {
      active = false;
      controller.abort();
    };
    // The caller owns loader stability through its dependency list.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...dependencies, revision]);

  const refresh = useCallback(() => {
    setRevision((current) => current + 1);
  }, []);

  return { data, loading, error, refresh };
}
