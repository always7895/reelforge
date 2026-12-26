import React from "react";
import { AbsoluteFill, Audio, Composition, OffthreadVideo, Sequence, interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { ThreeFxScene } from "./ThreeFxScene";

// type, not interface: Remotion needs an index signature on props
export type ThreeFxProps = {
  seed: number;
  title: string;
  subjectColor: string;
  keyColor: string;
  accentColor: string;
  background: string;
  particles: number;
};

export type ReelForgeSequence = {
  id: string;
  from: number;
  durationInFrames: number;
  src: string;
  startFrom: number;
  transition?: Record<string, unknown> | null;
  camera?: string;
};

export type ReelForgeOverlay = {
  from: number;
  durationInFrames: number;
  text: string;
  position: "top" | "center" | "bottom";
  size?: number;
  color?: string;
  backing?: string;
  wordMotion?: string;
  mode?: string;
  layer?: "top" | "behind_subject";
};

export type ReelForgeStems = {
  voice?: string | null;
  voiceover?: string | null;
  bed?: string | null;
  foley?: string | null;
  music?: string | null;
  [role: string]: string | null | undefined;
};

export type ReelForgeTimelineProps = {
  schema: "reelforge.remotion.props.v1";
  compositionId: string;
  width: number;
  height: number;
  fps: number;
  durationInFrames: number;
  look?: Record<string, unknown> | null;
  sequences: ReelForgeSequence[];
  overlays?: ReelForgeOverlay[];
  stems?: ReelForgeStems;
  subtitles?: string | null;
};

const Title: React.FC<{ text: string }> = ({ text }) => {
  const frame = useCurrentFrame();
  const { width, height, durationInFrames } = useVideoConfig();
  const fade = Math.max(1, Math.floor(durationInFrames / 4));
  const opacity =
    durationInFrames <= 2
      ? 1
      : interpolate(
          frame,
          durationInFrames >= 29
            ? [6, 14, durationInFrames - 14, durationInFrames - 6]
            : [0, fade, durationInFrames - fade, durationInFrames],
          [0, 1, 1, 0],
          { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
        );
  const size = Math.min(width, height) * 0.06;
  return (
    <AbsoluteFill style={{ padding: `${height * 0.12}px ${width * 0.12}px ${height * 0.2}px ${width * 0.08}px`, justifyContent: "flex-end", alignItems: "center" }}>
      <div
        style={{
          opacity,
          color: "#fff",
          background: "rgba(0,0,0,0.62)",
          boxShadow: `0 0 ${size * 0.35}px rgba(0,0,0,0.62)`,
          borderRadius: size * 0.3,
          padding: `${size * 0.2}px ${size * 0.4}px`,
          fontFamily: '"Noto Sans TC","Noto Sans CJK TC","Microsoft JhengHei",sans-serif',
          fontWeight: 600,
          fontSize: size,
          textAlign: "center",
        }}
      >
        {text}
      </div>
    </AbsoluteFill>
  );
};

const ThreeFx: React.FC<ThreeFxProps> = (props) => (
  <AbsoluteFill style={{ background: props.background }}>
    <ThreeFxScene {...props} />
    <Title text={props.title} />
  </AbsoluteFill>
);

const ReelForgeOverlayCard: React.FC<{ overlay: ReelForgeOverlay }> = ({ overlay }) => {
  const { width, height } = useVideoConfig();
  const fontSize = Math.round((overlay.size ?? 0.06) * Math.min(width, height));
  const justifyContent =
    overlay.position === "top" ? "flex-start" : overlay.position === "center" ? "center" : "flex-end";
  return (
    <AbsoluteFill
      style={{
        padding: `${height * 0.12}px ${width * 0.08}px ${height * 0.18}px ${width * 0.08}px`,
        justifyContent,
        alignItems: "center",
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          color: overlay.color ?? "#FFFFFF",
          background: "rgba(0,0,0,0.68)",
          borderRadius: Math.round(fontSize * 0.25),
          padding: `${Math.round(fontSize * 0.22)}px ${Math.round(fontSize * 0.45)}px`,
          fontFamily: '"Noto Sans TC","Noto Sans CJK TC","Microsoft JhengHei",sans-serif',
          fontWeight: 700,
          fontSize,
          textAlign: "center",
          maxWidth: "88%",
        }}
      >
        {overlay.text}
      </div>
    </AbsoluteFill>
  );
};

const ReelForgeTimeline: React.FC<ReelForgeTimelineProps> = ({ sequences, overlays = [], stems }) => {
  const voiceSrc = stems?.voice ?? stems?.voiceover ?? null;
  const bedSrc = stems?.bed ?? stems?.music ?? null;
  return (
    <AbsoluteFill style={{ background: "#000000" }}>
      {sequences.map((seq) => (
        <Sequence key={seq.id} from={seq.from} durationInFrames={seq.durationInFrames}>
          {seq.src ? <OffthreadVideo src={seq.src} startFrom={seq.startFrom} /> : null}
        </Sequence>
      ))}
      {overlays.map((ov, idx) => (
        <Sequence key={`ov-${idx}`} from={ov.from} durationInFrames={ov.durationInFrames}>
          {ov.text ? <ReelForgeOverlayCard overlay={ov} /> : null}
        </Sequence>
      ))}
      {bedSrc ? <Audio src={bedSrc} /> : null}
      {stems?.foley ? <Audio src={stems.foley} /> : null}
      {voiceSrc ? <Audio src={voiceSrc} /> : null}
    </AbsoluteFill>
  );
};

const defaults: ThreeFxProps = {
  seed: 20260101,
  title: "ReelForge",
  subjectColor: "#C9D2D6",
  keyColor: "#FFE9C8",
  accentColor: "#8FD3FF",
  background: "#1B2024",
  particles: 260,
};

const timelineDefaults: ReelForgeTimelineProps = {
  schema: "reelforge.remotion.props.v1",
  compositionId: "ReelForgeShort",
  width: 1080,
  height: 1920,
  fps: 24,
  durationInFrames: 96,
  sequences: [],
  overlays: [],
  stems: { voice: null, bed: null, foley: null },
  subtitles: null,
};

export const Root: React.FC = () => (
  <>
    <Composition id="ThreeFx" component={ThreeFx} durationInFrames={96} fps={24} width={1080} height={1920} defaultProps={defaults} />
    <Composition id="ThreeFxWide" component={ThreeFx} durationInFrames={96} fps={24} width={1920} height={1080} defaultProps={defaults} />
    <Composition
      id="ReelForgeShort"
      component={ReelForgeTimeline}
      durationInFrames={96}
      fps={24}
      width={1080}
      height={1920}
      defaultProps={timelineDefaults}
      calculateMetadata={({ props }) => ({
        durationInFrames: Math.max(1, props.durationInFrames),
        fps: Math.max(1, props.fps),
        width: Math.max(16, props.width),
        height: Math.max(16, props.height),
      })}
    />
  </>
);
