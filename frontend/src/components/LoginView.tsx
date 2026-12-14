"use client";

import React, { useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Lock,
  Mail,
  Moon,
  Sparkles,
  Sun,
} from "lucide-react";
import { forgotPassword, login, resetPassword, signup } from "@/lib/api";
import type { AuthSessionResponse, ThemeMode } from "@/types/rag";

export function getTimeAwareGreeting(
  displayName: string,
  now: Date = new Date()
): string {
  const cleanName = (displayName || "Student").trim();
  const hour = now.getHours();
  if (hour >= 5 && hour < 12) {
    return `Good morning, ${cleanName}`;
  }
  if (hour >= 12 && hour < 17) {
    return `Good afternoon, ${cleanName}`;
  }
  if (hour >= 17 && hour < 22) {
    return `Good evening, ${cleanName}`;
  }
  return `Working late, ${cleanName}?`;
}

interface LoginViewProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  onAuthenticated: (
    session: AuthSessionResponse,
    rememberMe: boolean
  ) => void;
}

export function LoginView({
  theme,
  onToggleTheme,
  onAuthenticated,
}: LoginViewProps) {
  const [mode, setMode] = useState<"login" | "signup" | "forgot">("login");
  const [resetStep, setResetStep] = useState<1 | 2>(1);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [resetCode, setResetCode] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showNewPassword, setShowNewPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successBanner, setSuccessBanner] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSuccessBanner(null);
    const cleanEmail = email.trim();
    if (!cleanEmail || !password) {
      setError("Please enter both your email and password.");
      return;
    }
    setLoading(true);
    try {
      const fn = mode === "signup" ? signup : login;
      const session = await fn({
        email: cleanEmail,
        password,
        remember_me: rememberMe,
      });
      onAuthenticated(session, rememberMe);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Authentication failed. Please try again."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSendResetCode = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    setError(null);
    setSuccessBanner(null);
    const cleanEmail = email.trim();
    if (!cleanEmail) {
      setError("Please enter your registered email address.");
      return;
    }
    setLoading(true);
    try {
      const res = await forgotPassword(cleanEmail);
      setSuccessBanner(
        res.dev_notice
          ? `${res.message}. (${res.dev_notice})`
          : res.message || "6-digit code sent to your email"
      );
      setResetStep(2);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not send verification code."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleResetPasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const cleanEmail = email.trim();
    const cleanCode = resetCode.trim();
    if (!cleanCode || cleanCode.length !== 6) {
      setError("Please enter the 6-digit verification code.");
      return;
    }
    if (newPassword.length < 6) {
      setError("New password must be at least 6 characters long.");
      return;
    }
    setLoading(true);
    try {
      await resetPassword({
        email: cleanEmail,
        code: cleanCode,
        new_password: newPassword,
      });
      setMode("login");
      setResetStep(1);
      setPassword("");
      setResetCode("");
      setNewPassword("");
      setSuccessBanner("Password reset successful! Sign in with your new password.");
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to reset password."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="ambient-empty-glow relative flex min-h-screen w-full flex-col items-center justify-center bg-[var(--bg-canvas)] px-4 py-8 text-[var(--text-primary)]">
      <button
        type="button"
        onClick={onToggleTheme}
        title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
        className="absolute right-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
      >
        {theme === "dark" ? (
          <>
            <Sun className="h-3.5 w-3.5" />
            <span>Light</span>
          </>
        ) : (
          <>
            <Moon className="h-3.5 w-3.5" />
            <span>Dark</span>
          </>
        )}
      </button>

      <div
        className="w-full max-w-[420px] rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 sm:p-8"
        style={{ boxShadow: "var(--shadow-composer)" }}
      >
        <div className="mb-6 text-center">
          <div className="mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-2xl bg-[var(--accent-blue)]/15 text-[var(--accent-blue)]">
            <Sparkles className="h-5 w-5" />
          </div>
          <h1 className="font-serif-display text-2xl sm:text-3xl font-normal tracking-tight text-[var(--text-primary)]">
            StudyRAG
          </h1>
          <p className="mt-1.5 text-xs text-[var(--text-muted)]">
            Your private, citation-grounded AI study workspace
          </p>
        </div>

        {mode === "forgot" ? (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <button
                type="button"
                onClick={() => {
                  setMode("login");
                  setResetStep(1);
                  setError(null);
                  setSuccessBanner(null);
                }}
                className="inline-flex items-center gap-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                <span>Back to Sign In</span>
              </button>
              <span className="text-[11px] font-medium text-[var(--accent-blue)]">
                Step {resetStep} of 2
              </span>
            </div>

            {successBanner && (
              <div
                className="flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs"
                style={{
                  backgroundColor: "var(--badge-success-bg)",
                  borderColor: "var(--badge-success-border)",
                  color: "var(--badge-success-text)",
                }}
              >
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{successBanner}</span>
              </div>
            )}

            {resetStep === 1 ? (
              <form onSubmit={handleSendResetCode} className="space-y-4">
                <div>
                  <label
                    htmlFor="reset-email"
                    className="block text-xs font-medium text-[var(--text-muted)] mb-1.5"
                  >
                    Registered Email Address
                  </label>
                  <div className="relative">
                    <Mail className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
                    <input
                      id="reset-email"
                      type="email"
                      autoComplete="email"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="suraj@gmail.com"
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2.5 pl-10 pr-3.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/60 focus:border-[var(--accent-blue)] focus:outline-none"
                    />
                  </div>
                </div>

                {error && (
                  <div
                    className="rounded-xl border px-3.5 py-2.5 text-xs"
                    style={{
                      backgroundColor: "var(--badge-error-bg)",
                      borderColor: "var(--badge-error-border)",
                      color: "var(--badge-error-text)",
                    }}
                  >
                    {error}
                  </div>
                )}

                <button
                  type="submit"
                  disabled={loading}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-[var(--accent-blue)] py-2.5 text-sm font-medium text-white hover:opacity-92 disabled:opacity-50 transition-opacity cursor-pointer"
                >
                  {loading ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <>
                      <span>Send Reset Code</span>
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </button>
              </form>
            ) : (
              <form onSubmit={handleResetPasswordSubmit} className="space-y-4">
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <label
                      htmlFor="reset-code"
                      className="block text-xs font-medium text-[var(--text-muted)]"
                    >
                      6-Digit Code
                    </label>
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void handleSendResetCode()}
                      className="text-[11px] font-medium text-[var(--accent-blue)] hover:underline disabled:opacity-50 cursor-pointer"
                    >
                      Resend code
                    </button>
                  </div>
                  <div className="relative">
                    <KeyRound className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
                    <input
                      id="reset-code"
                      type="text"
                      inputMode="numeric"
                      autoComplete="one-time-code"
                      required
                      maxLength={6}
                      value={resetCode}
                      onChange={(e) =>
                        setResetCode(e.target.value.replace(/\D/g, "").slice(0, 6))
                      }
                      placeholder="123456"
                      className="font-mono-code w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2.5 pl-10 pr-3.5 text-sm tracking-[0.28em] text-[var(--text-primary)] placeholder:tracking-normal placeholder:text-[var(--text-muted)]/60 focus:border-[var(--accent-blue)] focus:outline-none"
                    />
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="reset-new-password"
                    className="block text-xs font-medium text-[var(--text-muted)] mb-1.5"
                  >
                    New Password
                  </label>
                  <div className="relative">
                    <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
                    <input
                      id="reset-new-password"
                      type={showNewPassword ? "text" : "password"}
                      autoComplete="new-password"
                      required
                      minLength={6}
                      value={newPassword}
                      onChange={(e) => setNewPassword(e.target.value)}
                      placeholder="At least 6 characters"
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2.5 pl-10 pr-10 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/60 focus:border-[var(--accent-blue)] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => setShowNewPassword((prev) => !prev)}
                      aria-label={showNewPassword ? "Hide password" : "Show password"}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-lg p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                    >
                      {showNewPassword ? (
                        <EyeOff className="h-4 w-4" />
                      ) : (
                        <Eye className="h-4 w-4" />
                      )}
                    </button>
                  </div>
                </div>

                {error && (
                  <div
                    className="rounded-xl border px-3.5 py-2.5 text-xs"
                    style={{
                      backgroundColor: "var(--badge-error-bg)",
                      borderColor: "var(--badge-error-border)",
                      color: "var(--badge-error-text)",
                    }}
                  >
                    {error}
                  </div>
                )}

                <button
                  type="submit"
                  disabled={loading}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-[var(--accent-blue)] py-2.5 text-sm font-medium text-white hover:opacity-92 disabled:opacity-50 transition-opacity cursor-pointer"
                >
                  {loading ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <>
                      <span>Reset Password</span>
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </button>
              </form>
            )}
          </div>
        ) : (
          <>
            {/* Mode Tabs */}
            <div className="mb-5 grid grid-cols-2 gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-1">
              <button
                type="button"
                onClick={() => {
                  setMode("login");
                  setError(null);
                  setSuccessBanner(null);
                }}
                className={`rounded-xl py-2 text-xs font-medium transition-colors cursor-pointer ${
                  mode === "login"
                    ? "bg-[var(--accent-blue)] text-white"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode("signup");
                  setError(null);
                  setSuccessBanner(null);
                }}
                className={`rounded-xl py-2 text-xs font-medium transition-colors cursor-pointer ${
                  mode === "signup"
                    ? "bg-[var(--accent-blue)] text-white"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                Create Account
              </button>
            </div>

            {successBanner && (
              <div
                className="mb-4 flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs"
                style={{
                  backgroundColor: "var(--badge-success-bg)",
                  borderColor: "var(--badge-success-border)",
                  color: "var(--badge-success-text)",
                }}
              >
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{successBanner}</span>
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <label
                  htmlFor="auth-email"
                  className="block text-xs font-medium text-[var(--text-muted)] mb-1.5"
                >
                  Email Address
                </label>
                <div className="relative">
                  <Mail className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
                  <input
                    id="auth-email"
                    type="email"
                    autoComplete="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="suraj@gmail.com"
                    className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2.5 pl-10 pr-3.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/60 focus:border-[var(--accent-blue)] focus:outline-none"
                  />
                </div>
              </div>

              <div>
                <label
                  htmlFor="auth-password"
                  className="block text-xs font-medium text-[var(--text-muted)] mb-1.5"
                >
                  Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
                  <input
                    id="auth-password"
                    type={showPassword ? "text" : "password"}
                    autoComplete={
                      mode === "signup" ? "new-password" : "current-password"
                    }
                    required
                    minLength={6}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={
                      mode === "signup" ? "At least 6 characters" : "Enter password"
                    }
                    className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] py-2.5 pl-10 pr-10 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/60 focus:border-[var(--accent-blue)] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword((prev) => !prev)}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-lg p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                  >
                    {showPassword ? (
                      <EyeOff className="h-4 w-4" />
                    ) : (
                      <Eye className="h-4 w-4" />
                    )}
                  </button>
                </div>

                {mode === "login" && (
                  <div className="mt-1.5 flex justify-end">
                    <button
                      type="button"
                      onClick={() => {
                        setMode("forgot");
                        setResetStep(1);
                        setError(null);
                        setSuccessBanner(null);
                      }}
                      className="text-[11px] font-medium text-[var(--accent-blue)] hover:underline cursor-pointer"
                    >
                      Forgot password?
                    </button>
                  </div>
                )}
              </div>

              <label className="flex items-center gap-2 text-xs text-[var(--text-muted)] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="h-4 w-4 rounded border-[var(--border-subtle)] accent-[var(--accent-blue)]"
                />
                <span>Remember me for 30 days</span>
              </label>

              {error && (
                <div
                  className="rounded-xl border px-3.5 py-2.5 text-xs"
                  style={{
                    backgroundColor: "var(--badge-error-bg)",
                    borderColor: "var(--badge-error-border)",
                    color: "var(--badge-error-text)",
                  }}
                >
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-[var(--accent-blue)] py-2.5 text-sm font-medium text-white hover:opacity-92 disabled:opacity-50 transition-opacity cursor-pointer"
              >
                {loading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <>
                    <span>
                      {mode === "signup" ? "Create Account" : "Sign In"}
                    </span>
                    <ArrowRight className="h-4 w-4" />
                  </>
                )}
              </button>
              {mode === "login" && (
                <p className="text-center text-[11px] text-[var(--text-muted)]">
                  New here? Use the Create Account tab above. Sign-in errors never reveal whether an email is registered.
                </p>
              )}
            </form>
          </>
        )}

        <p className="mt-5 text-center text-[11px] text-[var(--text-muted)]">
          Every account gets isolated PDFs, subject folders, vector indices, and chat history.
        </p>
      </div>
    </div>
  );
}
