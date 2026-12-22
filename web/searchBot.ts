// The "Ricerca" level: network + search, which is too slow for the browser, played by the optional local
// server (python -m becaccino.serve). Only what the player to move knows is sent: its own hand, the
// briscola, who chose it, and the cards and words played so far this hand.
import { LocalMatchSnapshot, getCurrentHandHistory, getPlayer } from "../app/src/lib/becaccinoEngine";
import { parseCard } from "../app/src/lib/gameLogic";
import type { BotDecision } from "../app/src/lib/bot/becaccinoBot";
import { CALL_WORDS, RANK_KEYS, SUIT_KEYS } from "./rlBot";

const API = "/rl-api"; // proxied to the server by vite.config.ts

/** Is the search server running? Asked only by the local version: the published page has no server. */
export async function searchAvailable(): Promise<boolean> {
  if (!import.meta.env.DEV) return false;
  try {
    const response = await fetch(`${API}/health`);
    return response.ok && (await response.json()).ok === true;
  } catch {
    return false;
  }
}

function cardId(card: string) {
  const { suit, rank } = parseCard(card);
  return SUIT_KEYS.indexOf(suit) * 10 + RANK_KEYS.indexOf(rank);
}

function cardName(id: number) {
  return `${SUIT_KEYS[Math.floor(id / 10)]}-${RANK_KEYS[id % 10]}`;
}

/** `callBias`: as in chooseRlBotAction. */
export async function chooseSearchBotAction(
  match: LocalMatchSnapshot,
  playerId: string,
  callBias: number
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
        CALL_WORDS.indexOf(entry.callWord ?? "") + 1, // 0 = no word (only the lead can have one)
      ]);
  const response = await fetch(`${API}/act`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      trump: choosing || !room.briscolaSuit ? null : SUIT_KEYS.indexOf(room.briscolaSuit),
      chooser: rel(room.briscolaChooserId),
      hand: player.hand.map(cardId),
      plays,
      call_bias: callBias,
    }),
  });
  if (!response.ok) throw new Error(`Server di ricerca: errore ${response.status}.`);
  const answer = (await response.json()) as { suit: number; card: number; call: number; net_card: number; ms: number };

  if (choosing) {
    const suit = SUIT_KEYS[answer.suit];
    return {
      kind: "choose_briscola",
      action: suit,
      summary: `${player.name} sceglie ${suit} come briscola (rete RL).`,
      candidates: [],
      callWord: null,
    };
  }
  const card = cardName(answer.card);
  const callWord = answer.call ? CALL_WORDS[answer.call - 1] : null;
  const changed = answer.card === answer.net_card ? "" : `; la rete da sola: ${cardName(answer.net_card)}`;
  return {
    kind: "play_card",
    action: card,
    summary: `${player.name} gioca ${card}${callWord ? ` (${callWord})` : ""} (ricerca, ${answer.ms} ms${changed}).`,
    candidates: [],
    callWord,
  };
}
