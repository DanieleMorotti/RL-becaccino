import { Play, RotateCcw } from "lucide-react";
import { useState } from "react";
import { cn } from "../lib/utils";
import ConfirmNewMatch from "./ConfirmNewMatch";
import { BotLevel, shownLevels } from "./botLevels";

const NAME_STORAGE_KEY = "becaccino:local-name";
const TARGETS = [31, 41];
const FACTS = [
  { title: "Giocatori", text: "Tu e 3 bot" },
  { title: "Le carte", text: "Vedono solo le loro" },
  { title: "Allenamento", text: "69 milioni di mani" },
];

interface LocalSetupScreenProps {
  savedScore: string | null; // score of the match in progress, if there is one
  level: BotLevel | null; // the level of all the bots; null when they differ
  availableLevels: BotLevel[];
  networkFailed: boolean;
  onLevelChange: (level: BotLevel) => void;
  onRetryNetwork: () => void;
  onContinue: () => void;
  onStart: (playerName: string, targetPoints: number) => void;
}

function choiceClass(active: boolean) {
  return cn(
    "flex-1 rounded-xl px-3 py-2.5 text-sm font-semibold transition disabled:opacity-40",
    active ? "bg-emerald-700 text-white shadow" : "text-emerald-900 enabled:hover:bg-emerald-100"
  );
}

export default function LocalSetupScreen({
  savedScore,
  level,
  availableLevels,
  networkFailed,
  onLevelChange,
  onRetryNetwork,
  onContinue,
  onStart,
}: LocalSetupScreenProps) {
  const [playerName, setPlayerName] = useState(() => localStorage.getItem(NAME_STORAGE_KEY) ?? "");
  const [targetPoints, setTargetPoints] = useState(TARGETS[0]);
  const [isConfirmOpen, setIsConfirmOpen] = useState(false);

  const start = () => onStart(playerName.trim() || "Giocatore", targetPoints);

  return (
    <div className="relative min-h-screen overflow-hidden bg-gradient-to-b from-emerald-950 via-emerald-900 to-emerald-800">
      <div className="pointer-events-none absolute -top-24 left-1/2 h-80 w-80 -translate-x-1/2 rounded-full bg-amber-200/20 blur-3xl" />
      <div className="pointer-events-none absolute bottom-0 right-0 h-72 w-72 rounded-full bg-lime-300/10 blur-3xl" />

      {/* one column on a phone (title, form, facts); on a wide screen the form is on the right */}
      <div className="relative z-10 mx-auto grid min-h-screen max-w-5xl content-center gap-5 px-4 py-6 sm:gap-8 sm:px-6 sm:py-10 lg:grid-cols-[1.2fr_0.9fr]">
        <div className="text-emerald-50 lg:self-end">
          <div className="flex items-center gap-3 sm:gap-4">
            <img src={`${import.meta.env.BASE_URL}icons/logo.png`} alt="" className="h-16 w-16 sm:h-28 sm:w-28" />
            <span className="text-sm font-semibold uppercase tracking-[0.22em] text-emerald-100/80">RL-becaccino</span>
          </div>
          <h1 className="mt-3 text-2xl font-serif font-bold leading-tight sm:mt-6 sm:text-5xl">
            Gioca a Becaccino contro una rete neurale.
          </h1>
          <p className="mt-2 text-sm text-emerald-100/80 sm:mt-4 sm:text-lg">
            Ha imparato da sola, giocando contro se stessa. Conosce busso, volo e striscio.
          </p>
        </div>

        <div className="rounded-[28px] border border-emerald-100/20 bg-white/95 p-5 shadow-2xl shadow-emerald-950/30 backdrop-blur sm:p-6 lg:col-start-2 lg:row-span-2 lg:row-start-1 lg:self-center">
          {savedScore ? (
            <button
              onClick={onContinue}
              className="mb-5 flex w-full items-center justify-center gap-2 rounded-2xl bg-amber-400 px-4 py-3.5 font-semibold text-amber-950 shadow-lg shadow-amber-500/20 transition hover:bg-amber-300"
            >
              <RotateCcw className="h-5 w-5" />
              Continua la partita ({savedScore})
            </button>
          ) : null}

          <h2 className="text-xl font-serif font-bold text-emerald-950 sm:text-2xl">Nuova partita</h2>
          <form
            className="mt-4 space-y-4"
            onSubmit={(event) => {
              event.preventDefault();
              if (savedScore) setIsConfirmOpen(true);
              else start();
            }}
          >
            <div>
              <label htmlFor="player-name" className="mb-1.5 block text-sm font-medium text-emerald-900">Nome giocatore</label>
              <input
                id="player-name"
                value={playerName}
                onChange={(event) => {
                  setPlayerName(event.target.value);
                  localStorage.setItem(NAME_STORAGE_KEY, event.target.value);
                }}
                maxLength={18}
                autoComplete="off"
                className="w-full rounded-2xl border border-emerald-200 bg-emerald-50/70 px-4 py-2.5 text-emerald-950 outline-none transition focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20"
                placeholder="Il tuo nome"
              />
            </div>

            <div role="group" aria-label="Livello dei bot">
              <div className="mb-1.5 text-sm font-medium text-emerald-900">Livello dei bot</div>
              <div className="flex gap-1 rounded-2xl border border-emerald-200 bg-emerald-50/70 p-1">
                {shownLevels(availableLevels).map(({ level: value, label, help }) => (
                  <button
                    key={value}
                    type="button"
                    title={help}
                    aria-pressed={level === value}
                    disabled={!availableLevels.includes(value)}
                    onClick={() => onLevelChange(value)}
                    className={choiceClass(level === value)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {networkFailed ? (
                <p role="alert" className="mt-2 text-xs text-red-700">
                  La rete non è disponibile: i bot giocano al livello Facile.{" "}
                  <button type="button" onClick={onRetryNetwork} className="font-semibold underline">Riprova</button>
                </p>
              ) : (
                <p className="mt-2 text-xs text-emerald-800/75">
                  {level ? "Durante la partita puoi cambiarlo per ogni bot, da Info." : "Ora ogni bot ha il suo livello: scegline uno per tutti, o lascia così."}
                </p>
              )}
            </div>

            <div role="group" aria-label="Punti per vincere">
              <div className="mb-1.5 text-sm font-medium text-emerald-900">Punti per vincere</div>
              <div className="flex gap-1 rounded-2xl border border-emerald-200 bg-emerald-50/70 p-1">
                {TARGETS.map((points) => (
                  <button
                    key={points}
                    type="button"
                    aria-pressed={targetPoints === points}
                    onClick={() => setTargetPoints(points)}
                    className={choiceClass(targetPoints === points)}
                  >
                    {points}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="submit"
              className="flex w-full items-center justify-center gap-2 rounded-2xl bg-emerald-700 px-4 py-3.5 font-semibold text-white shadow-lg shadow-emerald-700/25 transition hover:bg-emerald-800"
            >
              <Play className="h-5 w-5" />
              Gioca
            </button>
          </form>
        </div>

        <div className="grid grid-cols-3 gap-2 text-emerald-50 sm:gap-3 lg:self-start">
          {FACTS.map(({ title, text }) => (
            <div key={title} className="rounded-2xl border border-white/10 bg-white/10 p-3 backdrop-blur sm:rounded-3xl sm:p-4">
              <div className="text-[10px] uppercase tracking-wider text-emerald-200 sm:text-xs">{title}</div>
              <div className="mt-1 text-sm font-bold sm:text-xl">{text}</div>
            </div>
          ))}
        </div>
      </div>

      {isConfirmOpen && savedScore ? (
        <ConfirmNewMatch score={savedScore} onConfirm={start} onCancel={() => setIsConfirmOpen(false)} />
      ) : null}
    </div>
  );
}
