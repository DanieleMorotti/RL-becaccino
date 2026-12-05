import {
  POINT_UNIT,
  buildDeck,
  cardPoints,
  compareCards,
  dealFullDeck,
  parseCard,
  pointsFromUnits,
  shuffle,
} from "./gameLogic";

export type Team = "A" | "B";
export type LocalPhase = "choose_briscola" | "playing" | "trick_end" | "hand_end" | "ended";
export type DebugEventType =
  | "match_start"
  | "choose_briscola"
  | "play_card"
  | "trick_end"
  | "hand_end"
  | "match_end";

export interface LocalPlayer {
  id: string;
  name: string;
  team: Team;
  hand: string[];
  isBot: boolean;
}

export interface TableEntry {
  playerId: string;
  card: string;
  callWord?: string;
}

export interface TrickRecord {
  handNumber: number;
  trickNumber: number;
  briscolaSuit: string;
  winnerId: string;
  points: number;
  entries: TableEntry[];
}

export interface DebugEvent {
  id: string;
  type: DebugEventType;
  handNumber: number;
  trickNumber: number;
  message: string;
}

export interface LocalRoomState {
  id: string;
  hostId: string;
  status: "playing" | "ended";
  phase: LocalPhase;
  targetPoints: number;
  handNumber: number;
  playerOrder: string[];
  teamByPlayer: Record<string, Team>;
  table: TableEntry[];
  history: TrickRecord[];
  events: DebugEvent[];
  briscolaSuit: string | null;
  briscolaChooserId: string;
  briscolaChooserIndex: number;
  turnIndex: number;
  trickWinnerId: string | null;
  trickCount: number;
  scoreTeamA: number;
  scoreTeamB: number;
  handTeamA: number;
  handTeamB: number;
}

export interface LocalUser {
  uid: string;
  displayName: string;
}

export interface LocalMatchSnapshot {
  room: LocalRoomState;
  players: LocalPlayer[];
  currentUser: LocalUser;
}

export function cloneMatch(match: LocalMatchSnapshot): LocalMatchSnapshot {
  return {
    currentUser: { ...match.currentUser },
    players: match.players.map((player) => ({
      ...player,
      hand: [...player.hand],
    })),
    room: {
      ...match.room,
      playerOrder: [...match.room.playerOrder],
      teamByPlayer: { ...match.room.teamByPlayer },
      table: match.room.table.map((entry) => ({ ...entry })),
      history: match.room.history.map((trick) => ({
        ...trick,
        entries: trick.entries.map((entry) => ({ ...entry })),
      })),
      events: match.room.events.map((event) => ({ ...event })),
    },
  };
}

function addEvent(match: LocalMatchSnapshot, type: DebugEventType, message: string) {
  const nextEvent: DebugEvent = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    type,
    message,
    handNumber: match.room.handNumber,
    trickNumber: match.room.trickCount,
  };

  match.room.events = [nextEvent, ...match.room.events].slice(0, 40);
}

function getPlayerIndex(match: LocalMatchSnapshot, playerId: string) {
  return match.players.findIndex((player) => player.id === playerId);
}

export function getPlayer(match: LocalMatchSnapshot, playerId: string) {
  return match.players.find((player) => player.id === playerId) ?? null;
}

export function getCurrentPlayerId(match: LocalMatchSnapshot) {
  return match.room.playerOrder[match.room.turnIndex] ?? null;
}

export function getPartnerId(match: LocalMatchSnapshot, playerId: string) {
  const team = match.room.teamByPlayer[playerId];
  return (
    match.room.playerOrder.find((id) => id !== playerId && match.room.teamByPlayer[id] === team) ?? null
  );
}

export function getCurrentHandHistory(match: LocalMatchSnapshot) {
  return match.room.history.filter((trick) => trick.handNumber === match.room.handNumber);
}

export function getPublicVoidSuits(match: LocalMatchSnapshot) {
  const voids: Record<string, Set<string>> = {};
  for (const player of match.players) {
    voids[player.id] = new Set<string>();
  }

  const applyEntries = (entries: TableEntry[]) => {
    if (!entries.length) return;
    const leadSuit = parseCard(entries[0].card).suit;
    for (const entry of entries.slice(1)) {
      const suit = parseCard(entry.card).suit;
      if (suit !== leadSuit) {
        voids[entry.playerId].add(leadSuit);
      }
    }
  };

  for (const trick of getCurrentHandHistory(match)) {
    applyEntries(trick.entries);
  }

  applyEntries(match.room.table);
  return voids;
}

export function getLegalCards(match: LocalMatchSnapshot, playerId: string) {
  const player = getPlayer(match, playerId);
  if (!player) return [];
  if (match.room.phase !== "playing") return [];
  if (getCurrentPlayerId(match) !== playerId) return [];

  const leadSuit = match.room.table.length ? parseCard(match.room.table[0].card).suit : null;
  if (!leadSuit) return [...player.hand];

  const cardsInLeadSuit = player.hand.filter((card) => parseCard(card).suit === leadSuit);
  return cardsInLeadSuit.length ? cardsInLeadSuit : [...player.hand];
}

export function isCardPlayable(match: LocalMatchSnapshot, playerId: string, card: string) {
  return getLegalCards(match, playerId).includes(card);
}

export function getWinningEntry(entries: TableEntry[], briscolaSuit: string) {
  if (!entries.length) return null;
  const leadSuit = parseCard(entries[0].card).suit;
  let winner = entries[0];
  for (const entry of entries.slice(1)) {
    if (compareCards(entry.card, winner.card, leadSuit, briscolaSuit) > 0) {
      winner = entry;
    }
  }
  return winner;
}

function buildPlayers(humanName: string): LocalPlayer[] {
  return [
    { id: "human", name: humanName.trim(), team: "A", hand: [], isBot: false },
    { id: "bot-left", name: "Bot SX", team: "B", hand: [], isBot: true },
    { id: "bot-top", name: "Bot Amico", team: "A", hand: [], isBot: true },
    { id: "bot-right", name: "Bot DX", team: "B", hand: [], isBot: true },
  ];
}

function assignHands(match: LocalMatchSnapshot, chooserIndex: number | null) {
  const order = match.room.playerOrder;
  const hands = dealFullDeck(order, shuffle(buildDeck()));
  for (const player of match.players) {
    player.hand = [...(hands[player.id] ?? [])];
  }

  const nextChooserIndex =
    chooserIndex ??
    (() => {
      const firstChooserId = order.find((id) => hands[id]?.includes("COINS-4")) ?? order[0];
      return order.indexOf(firstChooserId);
    })();

  match.room.briscolaSuit = null;
  match.room.briscolaChooserIndex = nextChooserIndex;
  match.room.briscolaChooserId = order[nextChooserIndex];
  match.room.turnIndex = nextChooserIndex;
  match.room.trickWinnerId = null;
  match.room.trickCount = 0;
  match.room.handTeamA = 0;
  match.room.handTeamB = 0;
  match.room.table = [];
  match.room.phase = "choose_briscola";
}

export function createLocalMatch(humanName: string, targetPoints: number): LocalMatchSnapshot {
  const players = buildPlayers(humanName);
  const playerOrder = players.map((player) => player.id);
  const match: LocalMatchSnapshot = {
    currentUser: {
      uid: "human",
      displayName: humanName.trim(),
    },
    players,
    room: {
      id: "LOCAL-BOT-LAB",
      hostId: "human",
      status: "playing",
      phase: "choose_briscola",
      targetPoints,
      handNumber: 1,
      playerOrder,
      teamByPlayer: players.reduce<Record<string, Team>>((acc, player) => {
        acc[player.id] = player.team;
        return acc;
      }, {}),
      table: [],
      history: [],
      events: [],
      briscolaSuit: null,
      briscolaChooserId: "human",
      briscolaChooserIndex: 0,
      turnIndex: 0,
      trickWinnerId: null,
      trickCount: 0,
      scoreTeamA: 0,
      scoreTeamB: 0,
      handTeamA: 0,
      handTeamB: 0,
    },
  };

  assignHands(match, null);
  addEvent(match, "match_start", "Partita locale avviata.");
  return match;
}

export function chooseBriscola(match: LocalMatchSnapshot, playerId: string, suit: string) {
  const next = cloneMatch(match);
  if (next.room.phase !== "choose_briscola") {
    throw new Error("La fase corrente non consente di scegliere la briscola.");
  }
  if (next.room.briscolaChooserId !== playerId) {
    throw new Error("Non e' il turno di questo giocatore per scegliere la briscola.");
  }

  next.room.briscolaSuit = suit;
  next.room.phase = "playing";
  next.room.turnIndex = next.room.briscolaChooserIndex;
  addEvent(
    next,
    "choose_briscola",
    `${getPlayer(next, playerId)?.name ?? playerId} ha scelto ${suit} come briscola.`
  );
  return next;
}

export function playCard(
  match: LocalMatchSnapshot,
  playerId: string,
  card: string,
  callWord?: string | null
) {
  const next = cloneMatch(match);
  if (!isCardPlayable(next, playerId, card)) {
    throw new Error("Carta non giocabile nello stato corrente.");
  }

  const playerIndex = getPlayerIndex(next, playerId);
  if (playerIndex === -1) {
    throw new Error("Giocatore non trovato.");
  }

  const hand = next.players[playerIndex].hand;
  const cardIndex = hand.indexOf(card);
  if (cardIndex === -1) {
    throw new Error("Carta non presente nella mano del giocatore.");
  }

  hand.splice(cardIndex, 1);
  const tableEntry: TableEntry = { playerId, card };
  if (!next.room.table.length && callWord) {
    tableEntry.callWord = callWord;
  }
  next.room.table = [...next.room.table, tableEntry];

  const playerName = next.players[playerIndex].name;
  const callSuffix = tableEntry.callWord ? ` (${tableEntry.callWord})` : "";
  addEvent(next, "play_card", `${playerName} gioca ${card}${callSuffix}.`);

  if (next.room.table.length < next.room.playerOrder.length) {
    next.room.turnIndex =
      (next.room.turnIndex - 1 + next.room.playerOrder.length) % next.room.playerOrder.length;
    return next;
  }

  const briscolaSuit = next.room.briscolaSuit;
  if (!briscolaSuit) {
    throw new Error("Briscola mancante durante la risoluzione della presa.");
  }

  const winningEntry = getWinningEntry(next.room.table, briscolaSuit);
  if (!winningEntry) {
    throw new Error("Impossibile determinare il vincitore della presa.");
  }

  next.room.phase = "trick_end";
  next.room.trickWinnerId = winningEntry.playerId;
  next.room.turnIndex = next.room.playerOrder.indexOf(winningEntry.playerId);
  return next;
}

export function resolveTrick(match: LocalMatchSnapshot) {
  const next = cloneMatch(match);
  if (next.room.phase !== "trick_end" || !next.room.briscolaSuit) {
    return next;
  }

  const winningEntry = getWinningEntry(next.room.table, next.room.briscolaSuit);
  if (!winningEntry) {
    return next;
  }

  const trickPoints = next.room.table.reduce((sum, entry) => sum + cardPoints(entry.card), 0);
  const winnerTeam = next.room.teamByPlayer[winningEntry.playerId];
  if (winnerTeam === "A") {
    next.room.handTeamA += trickPoints;
  } else {
    next.room.handTeamB += trickPoints;
  }

  next.room.trickCount += 1;
  next.room.history.push({
    handNumber: next.room.handNumber,
    trickNumber: next.room.trickCount,
    briscolaSuit: next.room.briscolaSuit,
    winnerId: winningEntry.playerId,
    points: trickPoints,
    entries: next.room.table.map((entry) => ({ ...entry })),
  });

  addEvent(
    next,
    "trick_end",
    `${getPlayer(next, winningEntry.playerId)?.name ?? winningEntry.playerId} prende ${trickPoints} punti.`
  );

  if (next.room.trickCount >= 10) {
    const bonusTeam = next.room.teamByPlayer[winningEntry.playerId];
    if (bonusTeam === "A") {
      next.room.handTeamA += POINT_UNIT;
    } else {
      next.room.handTeamB += POINT_UNIT;
    }

    next.room.scoreTeamA += pointsFromUnits(next.room.handTeamA);
    next.room.scoreTeamB += pointsFromUnits(next.room.handTeamB);
    next.room.table = [];
    next.room.phase = "hand_end";
    next.room.trickWinnerId = null;

    addEvent(
      next,
      "hand_end",
      `Fine mano ${next.room.handNumber}: Squadra A +${pointsFromUnits(next.room.handTeamA)}, Squadra B +${pointsFromUnits(next.room.handTeamB)}.`
    );
    return next;
  }

  next.room.table = [];
  next.room.phase = "playing";
  next.room.trickWinnerId = null;
  return next;
}

export function startNextHand(match: LocalMatchSnapshot) {
  const next = cloneMatch(match);
  if (next.room.phase !== "hand_end") {
    return next;
  }

  if (
    next.room.scoreTeamA >= next.room.targetPoints ||
    next.room.scoreTeamB >= next.room.targetPoints
  ) {
    next.room.phase = "ended";
    next.room.status = "ended";
    const winner =
      next.room.scoreTeamA > next.room.scoreTeamB
        ? "Squadra A"
        : next.room.scoreTeamB > next.room.scoreTeamA
          ? "Squadra B"
          : "Pareggio";
    addEvent(next, "match_end", `Partita terminata: ${winner}.`);
    return next;
  }

  next.room.handNumber += 1;
  const nextChooserIndex =
    (next.room.briscolaChooserIndex - 1 + next.room.playerOrder.length) % next.room.playerOrder.length;
  assignHands(next, nextChooserIndex);
  addEvent(next, "match_start", `Inizio mano ${next.room.handNumber}.`);
  return next;
}

export function getVisibleHands(match: LocalMatchSnapshot) {
  return match.players.map((player) => ({
    ...player,
    hand: [...player.hand].sort((a, b) => a.localeCompare(b)),
  }));
}

export function getTeamUnits(match: LocalMatchSnapshot, team: Team) {
  return team === "A" ? match.room.handTeamA : match.room.handTeamB;
}
