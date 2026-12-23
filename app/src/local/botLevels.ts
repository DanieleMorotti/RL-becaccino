/** How a bot plays: "facile" = the original app's MCTS bot, "normale" = the trained network, "ricerca" = network + search. */
export type BotLevel = "facile" | "normale" | "ricerca";

export const BOT_LEVELS: { level: BotLevel; label: string; help: string }[] = [
  { level: "facile", label: "Facile", help: "Il bot MCTS dell'app." },
  { level: "normale", label: "Normale", help: "La rete neurale allenata giocando contro se stessa." },
  { level: "ricerca", label: "Ricerca", help: "La rete, che prima di giocare prova le carte su molte distribuzioni possibili. Più lenta, non sempre più forte." },
];

/** The levels to show: Ricerca only while its server is running. */
export function shownLevels(available: BotLevel[]) {
  return BOT_LEVELS.filter(({ level }) => level !== "ricerca" || available.includes(level));
}

/** The level a bot really plays: the chosen one (default Normale), or the closest one available. */
export function playedLevel(chosen: BotLevel | undefined, available: BotLevel[]): BotLevel {
  const level = chosen ?? "normale";
  if (available.includes(level)) return level;
  return available.includes("normale") ? "normale" : "facile";
}
