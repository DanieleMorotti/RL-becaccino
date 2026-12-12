// Panel of the RL UI (not part of the app): how each bot plays, network alone or network + search,
// the search settings and how often it says a word. Changes apply from the bot's next move.
import { useState } from "react";
import type { LocalPlayer } from "../app/src/lib/becaccinoEngine";
import { BotSearchSettings, CallLevel, DEFAULT_CALLS, PRESETS, estimatedSeconds } from "./searchBot";

interface Props {
  bots: LocalPlayer[];
  humanTeam: string;
  canSearch: boolean; // false: the network runs in the browser, without search
  calls: boolean; // the network says words
  settings: Record<string, BotSearchSettings>;
  onChange: (botId: string, settings: BotSearchSettings) => void;
}

const CALL_LEVELS: { level: CallLevel; label: string }[] = [
  { level: "poche", label: "Poche" },
  { level: "normali", label: "Normali" },
  { level: "tante", label: "Tante" },
];

const HELP: Record<"k" | "pool" | "z", string> = {
  k: "Mani immaginate in cui ogni carta giocabile viene giocata fino alla fine. Di piu': stime meno rumorose, la ricerca corregge la rete piu' spesso.",
  pool: "Mani immaginate pesate in base a quanto spiegano le carte giocate dagli altri; ne vengono tenute k. Di piu': lettura migliore delle carte altrui.",
  z: "Quanto deve essere sicura la ricerca per cambiare la carta della rete (in errori standard). 0: cambia appena la media e' migliore, anche per rumore. 2: circa 98% di sicurezza. 4 o piu': quasi mai, gioca come la rete.",
};

const CALLS_HELP =
  "Quanto spesso il bot dice una parola quando apre (busso, volo, striscio; sempre vere). Tante: come ha imparato a giocare, circa 2 aperture su 3. Normali: circa 1 su 3, stessa forza misurata. Poche: circa 1 su 7, solo le parole di cui e' piu' sicuro; appena meno forte (-0,015 punti a mano).";

function Slider(props: {
  label: string;
  help: string;
  value: number;
  min: number;
  max: number;
  step: number;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  return (
    <label className={`block ${props.disabled ? "opacity-40" : ""}`} title={props.help}>
      <div className="flex justify-between text-xs text-emerald-200">
        <span>{props.label}</span>
        <span className="font-mono text-white">{props.value}</span>
      </div>
      <input
        type="range"
        className="w-full accent-emerald-400"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        disabled={props.disabled}
        onChange={(event) => props.onChange(Number(event.target.value))}
      />
    </label>
  );
}

export default function SearchPanel({ bots, humanTeam, canSearch, calls, settings, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const [showHelp, setShowHelp] = useState(false);

  return (
    <div className="fixed bottom-4 left-4 z-30 text-stone-100">
      {open ? (
        <div className="w-80 max-w-[calc(100vw-2rem)] max-h-[80vh] overflow-y-auto rounded-2xl border border-white/10 bg-emerald-900/95 p-3 shadow-2xl backdrop-blur-md">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-sm font-bold">{canSearch ? "Bot: rete e ricerca" : "Bot: rete (nel browser)"}</span>
            <div className="flex gap-2 text-xs">
              <button className="rounded-lg bg-white/10 px-2 py-1" onClick={() => setShowHelp((v) => !v)}>
                {showHelp ? "Nascondi aiuto" : "Aiuto"}
              </button>
              <button className="rounded-lg bg-white/10 px-2 py-1" onClick={() => setOpen(false)}>
                Chiudi
              </button>
            </div>
          </div>
          {showHelp ? (
            <div className="mb-3 space-y-1 rounded-xl bg-black/20 p-2 text-[11px] leading-snug text-emerald-100">
              {canSearch ? (
                <>
                  <p><b>k</b>: {HELP.k}</p>
                  <p><b>pool</b>: {HELP.pool}</p>
                  <p><b>z</b>: {HELP.z}</p>
                  <p>Valori provati: Normale (+0,74 punti a mano contro la rete da sola). Le altre combinazioni non sono ancora state misurate.</p>
                </>
              ) : (
                <p>Senza il server Python i bot giocano con la rete da sola, senza ricerca.</p>
              )}
              {calls ? <p><b>Parole</b>: {CALLS_HELP}</p> : <p>Questa rete non dice parole e non legge le tue.</p>}
            </div>
          ) : null}
          {bots.map((bot) => {
            const s = settings[bot.id] ?? PRESETS.Normale;
            const set = (patch: Partial<BotSearchSettings>) => onChange(bot.id, { ...s, ...patch });
            return (
              <div key={bot.id} className="mb-3 rounded-xl border border-white/10 bg-white/5 p-2">
                <div className="mb-1 flex items-center justify-between">
                  <span className="text-sm font-semibold">
                    {bot.name} <span className="text-xs text-emerald-300">({bot.team === humanTeam ? "compagno" : "avversario"})</span>
                  </span>
                  <span className="text-[11px] text-emerald-300">
                    {canSearch && s.search ? `~${estimatedSeconds(s).toFixed(1)} s/mossa` : "istantaneo"}
                  </span>
                </div>
                {calls ? (
                  <div className="mb-2 flex items-center gap-1" title={CALLS_HELP}>
                    <span className="w-14 text-xs text-emerald-200">Parole</span>
                    {CALL_LEVELS.map(({ level, label }) => (
                      <button
                        key={level}
                        className={`flex-1 rounded-lg px-1 py-1 text-[11px] ${
                          (s.calls ?? DEFAULT_CALLS) === level ? "bg-emerald-400 text-emerald-950 font-semibold" : "bg-white/10 hover:bg-white/20"
                        }`}
                        onClick={() => set({ calls: level })}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                ) : null}
                {canSearch ? (
                <>
                <div className="mb-2 flex gap-1">
                  {Object.entries(PRESETS).map(([name, preset]) => (
                    <button
                      key={name}
                      className="flex-1 rounded-lg bg-white/10 px-1 py-1 text-[11px] hover:bg-white/20"
                      onClick={() => onChange(bot.id, { ...preset, calls: s.calls })}
                    >
                      {name}
                    </button>
                  ))}
                </div>
                <label className="mb-1 flex items-center gap-2 text-xs">
                  <input type="checkbox" checked={s.search} onChange={(event) => set({ search: event.target.checked })} />
                  Ricerca attiva
                </label>
                <Slider label="k (mani giocate)" help={HELP.k} value={s.k} min={32} max={512} step={32} disabled={!s.search}
                  onChange={(k) => set({ k, pool: Math.max(s.pool, k) })} />
                <Slider label="pool (mani pesate)" help={HELP.pool} value={s.pool} min={256} max={8192} step={256} disabled={!s.search}
                  onChange={(pool) => set({ pool: Math.max(pool, s.k) })} />
                <Slider label="z (sicurezza per cambiare)" help={HELP.z} value={s.z} min={0} max={6} step={0.5} disabled={!s.search}
                  onChange={(z) => set({ z })} />
                </>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : (
        <button
          className="rounded-xl border border-white/10 bg-emerald-900/90 px-3 py-2 text-sm font-medium shadow-lg backdrop-blur-md"
          onClick={() => setOpen(true)}
        >
          Bot
        </button>
      )}
    </div>
  );
}
