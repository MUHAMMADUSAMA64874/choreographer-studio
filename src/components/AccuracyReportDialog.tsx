import React, { useEffect, useRef } from 'react';
import { Repeat, X } from 'lucide-react';
import type { AccuracyReport } from '../types/choreo';

interface AccuracyReportDialogProps {
  open: boolean;
  report: AccuracyReport | null;
  onClose: () => void;
  onRetryStep: (stepId: string) => void;
}

export const AccuracyReportDialog: React.FC<AccuracyReportDialogProps> = ({
  open,
  report,
  onClose,
  onRetryStep,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Light-dismiss fallback only where native closedBy is missing.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const handleClose = () => {
      dialog.returnValue = '';
      onClose();
    };
    dialog.addEventListener('close', handleClose);

    let cleanupPointer = () => {};
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      const outside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      const onDown = (e: PointerEvent) => {
        pressedOutside = outside(e);
      };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && outside(e)) dialog.close();
      };
      dialog.addEventListener('pointerdown', onDown);
      dialog.addEventListener('pointerup', onUp);
      cleanupPointer = () => {
        dialog.removeEventListener('pointerdown', onDown);
        dialog.removeEventListener('pointerup', onUp);
      };
    }

    return () => {
      dialog.removeEventListener('close', handleClose);
      cleanupPointer();
    };
  }, [onClose]);

  const grade =
    !report || report.samples === 0
      ? 'N/A'
      : report.overall >= 85
        ? 'S'
        : report.overall >= 75
          ? 'A'
          : report.overall >= 60
            ? 'B'
            : 'C';

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="report-dialog-title"
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <div className="report">
        <header>
          <div>
            <h2 id="report-dialog-title">Your practice report</h2>
            <p>{report && report.samples > 0 ? `Scored across ${report.samples} pose frames` : 'Play the song with the camera running to record accuracy.'}</p>
          </div>
          <form method="dialog"><button type="submit" aria-label="Close report"><X size={19} /></button></form>
        </header>

        {report && report.samples > 0 ? <>
          <dl className="report-figures">
            <div><dt>Grade</dt><dd>{grade}</dd></div>
            <div><dt>Overall</dt><dd>{report.overall}%</dd></div>
            <div><dt>Posture</dt><dd>{report.posture}%</dd></div>
            <div><dt>Timing</dt><dd>{report.timing}%</dd></div>
          </dl>
          <ul className="report-steps">
            {report.steps.map(s => <li key={s.stepId}>
              <span title={s.label}>{s.label}</span>
              <span className="bar"><i style={{ transform: `scaleX(${s.avgScore / 100})`,
                backgroundColor: s.avgScore >= 78 ? '#34d399' : s.avgScore >= 55 ? '#fbbf24' : '#fb7185' }} /></span>
              <span>{s.avgScore}%</span>
              <button type="button" aria-label={'Practise ' + s.label + ' again'} onClick={() => { onRetryStep(s.stepId); dialogRef.current?.close(); }}>
                <Repeat size={15} /> Retry
              </button>
            </li>)}
          </ul>
          <footer>
            <form method="dialog"><button type="submit">Close</button></form>
            {report.weakestStepId && <button type="button" autoFocus className="go"
              onClick={() => { onRetryStep(report.weakestStepId!); dialogRef.current?.close(); }}>
              <Repeat size={16} /> Loop weakest step
            </button>}
          </footer>
        </> : <p className="report-empty">Start the camera, press Play and dance along. Then open the report again.</p>}
      </div>
    </dialog>
  );
};
