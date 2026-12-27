"use client";

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

export type ThemeChoice = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";
export type ViewMode = "simple" | "expert";

interface UiPreferencesContextValue {
  themeChoice: ThemeChoice;
  resolvedTheme: ResolvedTheme;
  toggleTheme: () => void;
  setThemeChoice: (next: ThemeChoice) => void;
  viewMode: ViewMode;
  setViewMode: (next: ViewMode) => void;
  isExpert: boolean;
}

const THEME_STORAGE_KEY = "bitstockz.theme";
const MODE_STORAGE_KEY = "bitstockz.viewMode";

const UiPreferencesContext = createContext<UiPreferencesContextValue | null>(null);

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return "dark";
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyResolvedTheme(resolved: ResolvedTheme) {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  if (resolved === "dark") {
    root.classList.add("dark");
    root.classList.remove("light");
    root.style.colorScheme = "dark";
  } else {
    root.classList.remove("dark");
    root.classList.add("light");
    root.style.colorScheme = "light";
  }
}

export function UiPreferencesProvider({ children }: { children: ReactNode }) {
  const [themeChoice, setThemeChoiceState] = useState<ThemeChoice>("system");
  const [resolvedTheme, setResolvedTheme] = useState<ResolvedTheme>("dark");
  const [viewMode, setViewModeState] = useState<ViewMode>("simple");

  useEffect(() => {
    try {
      const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
      const initialChoice: ThemeChoice =
        savedTheme === "light" || savedTheme === "dark" || savedTheme === "system"
          ? savedTheme
          : "system";
      setThemeChoiceState(initialChoice);
      const resolved = initialChoice === "system" ? getSystemTheme() : initialChoice;
      setResolvedTheme(resolved);
      applyResolvedTheme(resolved);

      const savedMode = window.localStorage.getItem(MODE_STORAGE_KEY);
      if (savedMode === "simple" || savedMode === "expert") {
        setViewModeState(savedMode);
      }
    } catch {
      const resolved = getSystemTheme();
      setResolvedTheme(resolved);
      applyResolvedTheme(resolved);
    }
  }, []);

  useEffect(() => {
    if (themeChoice !== "system" || typeof window === "undefined" || !window.matchMedia) return;
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = (e: MediaQueryListEvent) => {
      const next: ResolvedTheme = e.matches ? "dark" : "light";
      setResolvedTheme(next);
      applyResolvedTheme(next);
    };
    media.addEventListener("change", listener);
    return () => media.removeEventListener("change", listener);
  }, [themeChoice]);

  const setThemeChoice = useCallback((next: ThemeChoice) => {
    setThemeChoiceState(next);
    const resolved = next === "system" ? getSystemTheme() : next;
    setResolvedTheme(resolved);
    applyResolvedTheme(resolved);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // Ignore storage errors
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeChoice(resolvedTheme === "dark" ? "light" : "dark");
  }, [resolvedTheme, setThemeChoice]);

  const setViewMode = useCallback((next: ViewMode) => {
    setViewModeState(next);
    try {
      window.localStorage.setItem(MODE_STORAGE_KEY, next);
    } catch {
      // Ignore storage errors
    }
  }, []);

  return (
    <UiPreferencesContext.Provider
      value={{
        themeChoice,
        resolvedTheme,
        toggleTheme,
        setThemeChoice,
        viewMode,
        setViewMode,
        isExpert: viewMode === "expert",
      }}
    >
      {children}
    </UiPreferencesContext.Provider>
  );
}

const FALLBACK_PREFS: UiPreferencesContextValue = {
  themeChoice: "system",
  resolvedTheme: "dark",
  toggleTheme: () => {},
  setThemeChoice: () => {},
  viewMode: "simple",
  setViewMode: () => {},
  isExpert: false,
};

export function useUiPreferences(): UiPreferencesContextValue {
  return useContext(UiPreferencesContext) ?? FALLBACK_PREFS;
}
