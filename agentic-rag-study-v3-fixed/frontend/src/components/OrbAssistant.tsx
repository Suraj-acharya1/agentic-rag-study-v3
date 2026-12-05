"use client";

import React, { useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { useLowPower3D } from "@/lib/useLowPower3D";

export type OrbState = "idle" | "thinking" | "streaming";

interface OrbAssistantProps {
  state?: OrbState;
  size?: number;
  lowPower?: boolean;
  className?: string;
}

const VERTEX_SHADER = `
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `
precision mediump float;
varying vec2 v_uv;
uniform float u_time;
uniform float u_energy;
uniform float u_ripple;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

void main() {
  vec2 uv = (v_uv - 0.5) * 2.15;
  float r = length(uv);
  if (r > 1.0) {
    float aura = exp(-4.8 * (r - 1.0)) * (0.35 + 0.25 * u_energy);
    gl_FragColor = vec4(vec3(0.22, 0.52, 0.98) * aura, aura);
    return;
  }

  float z = sqrt(max(0.0, 1.0 - r * r));
  vec3 normal = normalize(vec3(uv, z));
  float fresnel = pow(1.0 - z, 2.3);

  float t = u_time * (0.55 + u_energy * 1.15);
  vec2 flow = uv * 2.4 + vec2(sin(t * 0.7), cos(t * 0.6));
  float plasma = noise(flow + noise(flow * 1.8 - t));
  float wave = sin(r * (8.0 + u_ripple * 9.0) - t * 3.4) * 0.5 + 0.5;

  vec3 deepBlue = vec3(0.08, 0.24, 0.72);
  vec3 electricBlue = vec3(0.24, 0.56, 1.0);
  vec3 cyanCore = vec3(0.55, 0.86, 1.0);

  vec3 col = mix(deepBlue, electricBlue, clamp(plasma * 0.85 + 0.2, 0.0, 1.0));
  col = mix(col, cyanCore, fresnel * 0.82 + wave * (0.14 + 0.28 * u_ripple));

  // Glass specular highlight
  vec3 lightDir = normalize(vec3(-0.45, 0.62, 0.68));
  float spec = pow(max(dot(normal, lightDir), 0.0), 18.0);
  col += vec3(0.85, 0.95, 1.0) * spec * 0.72;

  float edgeAlpha = smoothstep(1.0, 0.92, r);
  gl_FragColor = vec4(col, edgeAlpha);
}
`;

/**
 * Lightweight 60fps glowing blue-plasma 3D glass orb with WebGL shader +
 * automatic CSS-shader fallback when WebGL is unavailable or low-power mode is active.
 */
export function OrbAssistant({
  state = "idle",
  size = 64,
  lowPower,
  className = "",
}: OrbAssistantProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const autoLowPower = useLowPower3D(lowPower);
  const [webglFailed, setWebglFailed] = useState(false);

  const stateRef = useRef<OrbState>(state);
  stateRef.current = state;

  useEffect(() => {
    if (autoLowPower || webglFailed) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const gl = canvas.getContext("webgl", {
      alpha: true,
      antialias: true,
      powerPreference: "low-power",
    });
    if (!gl) {
      setWebglFailed(true);
      return;
    }

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    };

    const vs = compile(gl.VERTEX_SHADER, VERTEX_SHADER);
    const fs = compile(gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    if (!vs || !fs) {
      setWebglFailed(true);
      return;
    }

    const prog = gl.createProgram();
    if (!prog) {
      setWebglFailed(true);
      return;
    }
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      setWebglFailed(true);
      return;
    }

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );

    const aPos = gl.getAttribLocation(prog, "a_pos");
    const uTime = gl.getUniformLocation(prog, "u_time");
    const uEnergy = gl.getUniformLocation(prog, "u_energy");
    const uRipple = gl.getUniformLocation(prog, "u_ripple");

    let rafId = 0;
    const start = performance.now();
    let energySmooth = 0.25;
    let rippleSmooth = 0.0;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);

    const render = (now: number) => {
      const curState = stateRef.current;
      const targetEnergy =
        curState === "streaming" ? 1.0 : curState === "thinking" ? 0.72 : 0.22;
      const targetRipple =
        curState === "streaming" ? 1.0 : curState === "thinking" ? 0.42 : 0.05;

      energySmooth += (targetEnergy - energySmooth) * 0.08;
      rippleSmooth += (targetRipple - rippleSmooth) * 0.1;

      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(prog);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

      gl.uniform1f(uTime, (now - start) / 1000);
      gl.uniform1f(uEnergy, energySmooth);
      gl.uniform1f(uRipple, rippleSmooth);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);

    return () => {
      window.cancelAnimationFrame(rafId);
      gl.deleteBuffer(buffer);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      gl.deleteProgram(prog);
    };
  }, [autoLowPower, size, webglFailed]);

  const wrapperAnimClass = autoLowPower
    ? ""
    : state === "streaming"
      ? "orb-ripple-active"
      : state === "thinking"
        ? "orb-pulse-active"
        : "orb-float-idle";

  if (autoLowPower || webglFailed) {
    return (
      <div
        className={`relative inline-flex items-center justify-center rounded-full ${wrapperAnimClass} ${className}`}
        style={{
          width: size,
          height: size,
          background:
            "radial-gradient(circle at 32% 28%, rgba(147,197,253,0.95), rgba(59,130,246,0.9) 48%, rgba(29,78,216,0.95) 100%)",
          boxShadow:
            state === "streaming"
              ? "0 0 28px rgba(59,130,246,0.55), inset 0 0 12px rgba(255,255,255,0.45)"
              : "0 0 18px rgba(59,130,246,0.35), inset 0 0 10px rgba(255,255,255,0.35)",
        }}
        aria-label={`StudyRAG assistant orb (${state})`}
      >
        <Sparkles
          className="text-white/90"
          style={{ width: Math.round(size * 0.4), height: Math.round(size * 0.4) }}
        />
      </div>
    );
  }

  return (
    <div
      className={`relative inline-flex items-center justify-center rounded-full ${wrapperAnimClass} ${className}`}
      style={{ width: size, height: size }}
      aria-label={`StudyRAG 3D orb (${state})`}
    >
      <div
        className="pointer-events-none absolute inset-1 rounded-full blur-md transition-opacity duration-500"
        style={{
          background:
            "radial-gradient(circle, rgba(96,165,250,0.55) 0%, rgba(59,130,246,0.18) 65%, transparent 100%)",
          opacity: state === "idle" ? 0.55 : 0.95,
        }}
      />
      <canvas
        ref={canvasRef}
        className="relative z-10 block h-full w-full rounded-full"
        style={{ width: size, height: size }}
      />
    </div>
  );
}
