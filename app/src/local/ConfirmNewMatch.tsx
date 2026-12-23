interface ConfirmNewMatchProps {
  score: string;
  onConfirm: () => void;
  onCancel: () => void;
}

/** Asked before a new match replaces the one in progress. */
export default function ConfirmNewMatch({ score, onConfirm, onCancel }: ConfirmNewMatchProps) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-sm"
      onClick={onCancel}
      onKeyDown={(event) => event.key === "Escape" && onCancel()}
    >
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-title"
        aria-describedby="confirm-text"
        className="w-full max-w-sm rounded-[28px] bg-white p-6 text-center text-stone-900 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
      >
        <h2 id="confirm-title" className="text-xl font-serif font-bold text-emerald-950">Iniziare una nuova partita?</h2>
        <p id="confirm-text" className="mt-2 text-sm text-emerald-800/80">La partita in corso ({score}) andrà persa.</p>
        <div className="mt-6 grid grid-cols-2 gap-3">
          <button
            autoFocus
            onClick={onCancel}
            className="rounded-2xl border border-emerald-200 px-4 py-3 text-sm font-semibold text-emerald-950 transition hover:bg-emerald-50"
          >
            Annulla
          </button>
          <button
            onClick={onConfirm}
            className="rounded-2xl bg-emerald-700 px-4 py-3 text-sm font-semibold text-white transition hover:bg-emerald-800"
          >
            Nuova partita
          </button>
        </div>
      </div>
    </div>
  );
}
