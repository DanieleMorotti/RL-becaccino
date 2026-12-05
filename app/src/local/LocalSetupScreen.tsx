import { Play, WandSparkles } from "lucide-react";
import { useEffect, useState } from "react";

interface LocalSetupScreenProps {
  onStart: (playerName: string, targetPoints: number) => void;
}

export default function LocalSetupScreen({ onStart }: LocalSetupScreenProps) {
  const [playerName, setPlayerName] = useState("Tester");
  const [targetPoints, setTargetPoints] = useState("31");

  useEffect(() => {
    const savedName = localStorage.getItem("becaccino:local-name");
    if (savedName) {
      setPlayerName(savedName);
    }
  }, []);

  return (
    <div className="relative min-h-screen overflow-hidden bg-gradient-to-b from-emerald-950 via-emerald-900 to-emerald-800">
      <div className="pointer-events-none absolute -top-24 left-1/2 h-80 w-80 -translate-x-1/2 rounded-full bg-amber-200/20 blur-3xl" />
      <div className="pointer-events-none absolute bottom-0 right-0 h-72 w-72 rounded-full bg-lime-300/10 blur-3xl" />

      <div className="relative z-10 mx-auto flex min-h-screen max-w-5xl items-center px-6 py-10">
        <div className="grid w-full gap-8 lg:grid-cols-[1.2fr_0.9fr]">
          <div className="flex flex-col justify-center gap-6 text-emerald-50">
            <div className="inline-flex w-fit items-center gap-2 rounded-full border border-emerald-200/20 bg-white/10 px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.22em] text-emerald-100/80">
              <WandSparkles className="h-4 w-4" />
              Local Bot Lab
            </div>
            <div>
              <h1 className="max-w-3xl text-4xl font-serif font-bold leading-tight sm:text-5xl">
                Ambiente locale per testare i bot dentro l&apos;interfaccia di gioco.
              </h1>
              <p className="mt-4 max-w-2xl text-base text-emerald-100/80 sm:text-lg">
                Una sola postazione umana, tre bot automatici, tutte le mani visibili e un pannello per decidere impostazioni dei bot.
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-3xl border border-white/10 bg-white/10 p-4 backdrop-blur">
                <div className="text-xs uppercase tracking-[0.2em] text-emerald-200">Giocatori</div>
                <div className="mt-2 text-2xl font-bold">1 umano + 3 bot</div>
              </div>
              <div className="rounded-3xl border border-white/10 bg-white/10 p-4 backdrop-blur">
                <div className="text-xs uppercase tracking-[0.2em] text-emerald-200">Visibilita</div>
                <div className="mt-2 text-2xl font-bold">Tutte le mani</div>
              </div>
              <div className="rounded-3xl border border-white/10 bg-white/10 p-4 backdrop-blur">
                <div className="text-xs uppercase tracking-[0.2em] text-emerald-200">Controllo</div>
                <div className="mt-2 text-2xl font-bold">Auto o step</div>
              </div>
            </div>
          </div>

          <div className="rounded-[32px] border border-emerald-100/20 bg-white/95 p-6 shadow-2xl shadow-emerald-950/30 backdrop-blur">
            <div className="mb-6">
              <h2 className="text-2xl font-serif font-bold text-emerald-950">Avvia sessione</h2>
              <p className="mt-2 text-sm text-emerald-800/75">
                I bot usano euristiche e un algoritmo di ricerca per scegliere le mosse, tutto in locale.
              </p>
            </div>

            <div className="space-y-4">
              <div>
                <label className="mb-1.5 block text-sm font-medium text-emerald-900">Nome giocatore</label>
                <input
                  value={playerName}
                  onChange={(event) => {
                    setPlayerName(event.target.value);
                    localStorage.setItem("becaccino:local-name", event.target.value);
                  }}
                  maxLength={18}
                  className="w-full rounded-2xl border border-emerald-200 bg-emerald-50/70 px-4 py-3 text-emerald-950 outline-none transition focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20"
                  placeholder="Es. Tester"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-sm font-medium text-emerald-900">Punti per vincere</label>
                <select
                  value={targetPoints}
                  onChange={(event) => setTargetPoints(event.target.value)}
                  className="w-full rounded-2xl border border-emerald-200 bg-emerald-50/70 px-4 py-3 text-emerald-950 outline-none transition focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20"
                >
                  <option value="31">31 punti</option>
                  <option value="41">41 punti</option>
                </select>
              </div>

              <button
                onClick={() => onStart(playerName.trim() || "Tester", Number(targetPoints))}
                className="flex w-full items-center justify-center gap-2 rounded-2xl bg-emerald-700 px-4 py-3.5 font-semibold text-white shadow-lg shadow-emerald-700/25 transition hover:bg-emerald-800"
              >
                <Play className="h-5 w-5" />
                Avvia tavolo locale
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
