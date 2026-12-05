// Bot moves from the local Python server (`python -m becaccino.serve`): the trained network plus
// decision-time search, which is too slow to run in the browser. Only what the player to move
// knows is sent: its own hand, the briscola, who chose it and the cards played so far this hand.
import { LocalMatchSnapshot, getCurrentHandHistory, getPlayer } from "../app/src/lib/becaccinoEngine";
import { parseCard } from "../app/src/lib/gameLogic";
import type { BotDecision } from "../app/src/lib/bot/becaccinoBot";
import { RANK_KEYS, SUIT_KEYS } from "./rlBot";

const API = "/rl-api"; // proxied by rl/web/vite.config.ts to the Python server

/** How one bot plays: the network alone, or network + search with these settings. */
export interface BotSearchSettings {
  search: boolean;
  k: number; // deals played out for every legal card
  pool: number; // deals weighted by how well they explain the others' play, k of them kept
  z: number; // confidence needed to override the network's card, in standard errors
}

export const PRESETS: Record<string, BotSearchSettings> = {
  Normale: { search: true, k: 128, pool: 2048, z: 2 },
  Forte: { search: true, k: 384, pool: 6144, z: 2 },
};

/** Rough seconds per move on 2 CPU threads, from measured timings (weighting ~2/3, play-outs ~1/3 at the default). */
export function estimatedSeconds(s: BotSearchSettings) {
  if (!s.search) return 0;
  return 0.27 * (s.pool / 2048) + 0.13 * (s.k / 128);
}

function cardId(card: string) {
  const { suit, rank } = parseCard(card);
  return SUIT_KEYS.indexOf(suit) * 10 + RANK_KEYS.indexOf(rank);
}

function cardName(id: number) {
  return `${SUIT_KEYS[Math.floor(id / 10)]}-${RANK_KEYS[id % 10]}`;
}

/** Name of the agent the server plays, or null if there is none. The dev server starts it together
 * with the UI and answers 503 {starting: true} while it loads (slower on some machines), so wait
 * for it up to `waitMs`; any other answer means no server (not started, or a static build). */
export async function searchServerInfo(waitMs = 60000): Promise<string | null> {
  const until = Date.now() + waitMs;
  for (;;) {
    try {
      const response = await fetch(`${API}/health`);
      if (response.ok) return ((await response.json()) as { agent: string }).agent;
      const starting = response.status === 503 && ((await response.json()) as { starting?: boolean }).starting;
      if (!starting) return null;
    } catch {
      // not reachable yet
    }
    if (Date.now() > until) return null;
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

export async function chooseSearchBotAction(
  match: LocalMatchSnapshot,
  playerId: string,
  settings: BotSearchSettings
): Promise<BotDecision> {
  const room = match.room;
  const player = getPlayer(match, playerId);
  if (!player) throw new Error("Bot non trovato.");
  const order = room.playerOrder;
  const me = order.indexOf(playerId);
  const rel = (id: string) => (me - order.indexOf(id) + 4) % 4; // the engine walks playerOrder backwards
  const choosing = room.phase === "choose_briscola";
  const plays = choosing
    ? []
    : [...getCurrentHandHistory(match).flatMap((trick) => trick.entries), ...room.table].map((entry) => [
        rel(entry.playerId),
        cardId(entry.card),
      ]);
  const request = {
    trump: choosing || !room.briscolaSuit ? null : SUIT_KEYS.indexOf(room.briscolaSuit),
    chooser: rel(room.briscolaChooserId),
    hand: player.hand.map(cardId),
    plays,
    plain: !settings.search,
    k: settings.k,
    pool: settings.pool,
    z: settings.z,
  };
  const response = await fetch(`${API}/act`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  const answer = (await response.json()) as { suit?: number; card?: number; net_card?: number; ms?: number; error?: string };
  if (!response.ok || answer.error) throw new Error(answer.error ?? `Server di ricerca: errore ${response.status}.`);

  if (choosing) {
    const suit = SUIT_KEYS[answer.suit ?? 0];
    return {
      kind: "choose_briscola",
      action: suit,
      summary: `${player.name} sceglie ${suit} come briscola (${settings.search ? "rete + ricerca" : "rete"}).`,
      candidates: [],
      callWord: null,
    };
  }
  const card = cardName(answer.card ?? 0);
  const changed = answer.card !== answer.net_card;
  return {
    kind: "play_card",
    action: card,
    summary:
      `${player.name} gioca ${card} (${settings.search ? `ricerca k=${settings.k}, pool=${settings.pool}, z=${settings.z}` : "rete"}, ${answer.ms} ms` +
      (changed ? `; la rete da sola avrebbe giocato ${cardName(answer.net_card ?? 0)})` : ")"),
    candidates: [],
    callWord: null,
  };
}
