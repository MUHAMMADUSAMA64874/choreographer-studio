import { Fragment, memo, useEffect, useRef, useState } from 'react';
import { Repeat } from 'lucide-react';
import type { ChoreoStep, ChoreoV1 } from '../types/choreo';
import { computeWorldJoints, type JointName } from '../engine/joints';
import { MODES, modeBlocked, type MotionMode, type MotionOptions } from '../engine/motionMode';

interface StepTimelineProps {
  choreo: ChoreoV1;
  isPlaying: boolean;
  loopStepId: string | null;
  activeStep: ChoreoStep | null;
  onSelectStep: (step: ChoreoStep, fromKeyboard: boolean) => void;
  onRegenerate: () => void;
  canRegenerate: boolean;
  mode: MotionMode;
  options: MotionOptions;
  manual: boolean;
  onMode: (mode: MotionMode) => void;
  onAiKey?: () => void;
}

export const moveLabel = (step: ChoreoStep) => step.moveName;

export function fmtTime(seconds: number) {
  const t = Math.max(0, Math.floor(seconds));
  return Math.floor(t / 60) + ':' + String(t % 60).padStart(2, '0');
}

// Sample the actual take. Favor poses with enough limb separation to read at 40px.
export const Pose = memo(function Pose({motion, step, half}: {motion: ChoreoV1['motion']; step: ChoreoStep; half?: 'reply'}) {
  const poses = Array.from({length: 7}, (_, k) => {
    const i = half ? 3 + k / 2 : k;
    const index = step.startFrame + Math.round((step.endFrame - step.startFrame) * (i + 1) / 8);
    const joints = computeWorldJoints(motion.frames[index]);
    return { joints, score: Math.abs(joints.leftHand[0] - joints.rightHand[0])
      + Math.abs(joints.leftHand[1] - joints.rightHand[1])
      + Math.abs(joints.leftFoot[0] - joints.rightFoot[0]) };
  });
  const { joints } = poses.reduce((a,b) => a.score > b.score ? a : b);
  const project = (key: JointName) => [joints[key][0] + joints[key][2] * .2, -joints[key][1] + joints[key][2] * .08];
  const line = (...keys: JointName[]) => keys.map(key => project(key).join(',')).join(' ');
  const xy = (Object.keys(joints) as JointName[]).map(project);
  const x = xy.map(p => p[0]), y = xy.map(p => p[1]);
  const [hx,hy] = project('head');
  const box = [Math.min(...x)-.14, Math.min(...y,hy-.15)-.10, Math.max(...x)-Math.min(...x)+.28,
    Math.max(...y)-Math.min(...y,hy-.15)+.2].join(' ');
  return <svg width="42" height="42" aria-hidden="true" viewBox={box} className="pose"
    stroke="currentColor" fill="none" strokeLinecap="round" strokeLinejoin="round">
    <polyline strokeWidth={.113} points={line('rightFoot','rightLowerLeg','rightUpperLeg','leftUpperLeg','leftLowerLeg','leftFoot')} />
    <polyline strokeWidth={.178} points={line('hips','chest','upperChest')} />
    <polyline strokeWidth={.092} points={line('rightHand','rightLowerArm','rightUpperArm','upperChest','leftUpperArm','leftLowerArm','leftHand')} />
    <polyline strokeWidth={.082} points={line('upperChest','neck','head')} />
    <circle cx={hx} cy={hy-.045} r={.113} fill="currentColor" stroke="none" />
  </svg>;
});

export function StepTimeline({choreo, activeStep, loopStepId, onSelectStep, canRegenerate, onRegenerate, isPlaying, mode, options, manual, onAiKey, onMode}: StepTimelineProps) {
  const availableMode = modeBlocked(mode, options, manual) ? 'adaptive' : mode;
  const list = useRef<HTMLDivElement>(null);
  const [focused, setFocused] = useState<string | null>(null);
  const entry = focused && choreo.steps.some(step => step.id === focused)
    ? focused : activeStep?.id ?? choreo.steps[0]?.id;
  useEffect(() => {
    const container = list.current;
    const current = container?.querySelector<HTMLElement>('[aria-current="step"]');
    if (!container || !current || container.querySelector('.step-row:focus-visible')) return;
    const row = current.getBoundingClientRect();
    const panel = container.getBoundingClientRect();
    // The section heading stays pinned over the first 40px.
    if (row.top < panel.top + 40 || row.bottom > panel.bottom) {
      container.scrollTop += row.top - panel.top + (row.height - panel.height) / 2;
    }
  }, [activeStep]); // not on focus: scrolling between press and release would lose the click

  return <>
    {canRegenerate && <details className="new-steps" key={choreo.meta.style} open={choreo.meta.style !== 'From video'}>
      <summary>Show new steps for this song</summary>
      <div className="step-foot">
      <label className="step-mode"><span>Movement</span>
        <select value={availableMode} aria-describedby="movement-help" onChange={e => onMode(e.currentTarget.value as MotionMode)}>
          {MODES.map(item => {
            const blocked = modeBlocked(item.id, options, manual);
            return <option key={item.id} value={item.id} disabled={!!blocked && blocked !== 'connect it'}>{item.label}{blocked ? ` (${blocked})` : ''}</option>;
          })}
        </select>
      </label>
      <button type="button" onClick={onRegenerate}>New steps</button>
      <small id="movement-help">{MODES.find(item => item.id === availableMode)?.hint}
        <span className="sr-only"> Changing movement generates a routine immediately.</span>
        {availableMode === 'cloud' && <button type="button" className="ai-settings" onClick={onAiKey}>AI and model</button>}
      </small>
    </div></details>}
    <span id="step-keys" className="sr-only">Use up and down arrows, Home or End to browse. Press Enter to play a step.</span>
    <div ref={list} className="step-list" role="group" aria-label="Routine steps" aria-describedby="step-keys"
      onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setFocused(null); }}>
      {choreo.steps.length === 0 && <p>Upload a song to create steps.</p>}
      {choreo.steps.map((step, index) => {
        const active = activeStep?.id === step.id;
        const opens = step.section !== choreo.steps[index-1]?.section;
        return <Fragment key={step.id}>
          {opens && <div className="step-section"><span>{step.section}</span></div>}
          <button
          type="button" aria-current={active ? 'step' : undefined}
          tabIndex={entry === step.id ? 0 : -1}
          onFocus={() => setFocused(step.id)}
          onKeyDown={event => {
            if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
            const last = choreo.steps.length - 1;
            const target = event.key === 'Home' ? 0 : event.key === 'End' ? last :
              event.key === 'ArrowDown' ? Math.min(index + 1, last) :
              event.key === 'ArrowUp' ? Math.max(index - 1, 0) : null;
            if (target === null) return;
            event.preventDefault();
            list.current?.querySelectorAll<HTMLButtonElement>('.step-row')[target]?.focus();
          }}
          title={`Step ${index + 1}: ${moveLabel(step)}. ${step.cue}`}
          onClick={event => onSelectStep(step, event.detail === 0)}
          className="step-row">
          <span className="step-number">{String(index + 1).padStart(2, '0')}</span>
          <span className="pose-frame"><Pose motion={choreo.motion} step={step} /></span>
          <span className="step-text">
            <strong>{step.gesture ?? moveLabel(step)}{step.reply && <span className="answer-label">, {step.reply}</span>}</strong>
            <small>{[step.footwork, step.mood !== 'Timing only' && step.mood?.toLowerCase()].filter(Boolean).join(', ') || step.cue}</small>
          </span>
          <span className="step-side"><span>{fmtTime(step.startSec)}</span>{loopStepId === step.id ? <Repeat size={16} aria-label="Looping" /> :
            active ? <span aria-hidden="true" className={isPlaying ? 'meters moving' : 'meters'}><i /><i /><i /><i /></span> :
              <span className="difficulty" aria-label={step.difficulty} title={step.difficulty} data-level={step.difficulty}>
                <i /><i /><i />
              </span>}</span>
        </button></Fragment>;
      })}
    </div>
  </>;
}
