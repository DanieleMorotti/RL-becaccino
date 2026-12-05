import {
  LocalMatchSnapshot,
  TableEntry,
  Team,
  cloneMatch,
  getCurrentHandHistory,
  getCurrentPlayerId,
  getLegalCards,
  getPartnerId,
  getPlayer,
  getPublicVoidSuits,
  getTeamUnits,
  getWinningEntry,
  playCard,
  resolveTrick,
} from "../becaccinoEngine";
import { SearchChildDebug, PUCTSearch, SearchConfig, SearchableState } from "./puct";
import { POINT_UNIT, TRICK_ORDER, TRICK_RANK, buildDeck, cardPoints, parseCard } from "../gameLogic";

const TOTAL_HAND_UNITS = 35;

export interface BotSettings {
  iterations: number;
  explorationC: number;
  maxDepth: number;
  rolloutCount: number;
  blendRolloutAndValue: number;
  briscolaLengthWeight: number;
  losingPointPenalty: number;
  riskyAcePenalty: number;
  winnerContinuationBonus: number;
}

export const DEFAULT_BOT_SETTINGS: BotSettings = {
  iterations: 500,
  explorationC: 1.2,
  maxDepth: 50,
  rolloutCount: 1,
  blendRolloutAndValue: 0.35,
  briscolaLengthWeight: 0.9,
  losingPointPenalty: 2.9,
  riskyAcePenalty: 3.0,
  winnerContinuationBonus: 1.0,
};

export interface BotDecision {
  kind: "choose_briscola" | "play_card";
  action: string;
  summary: string;
  candidates: SearchChildDebug<string>[];
  callWord?: string | null;
}

function sortCards(cards: string[]) {
  return [...cards].sort((left, right) => {
    const leftCard = parseCard(left);
    const rightCard = parseCard(right);
    if (leftCard.suit !== rightCard.suit) {
      return leftCard.suit.localeCompare(rightCard.suit);
    }
    return (TRICK_RANK.get(leftCard.rank) ?? 99) - (TRICK_RANK.get(rightCard.rank) ?? 99);
  });
}

function shuffleInPlace<T>(values: T[], rng: () => number) {
  for (let index = values.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(rng() * (index + 1));
    [values[index], values[swapIndex]] = [values[swapIndex], values[index]];
  }
  return values;
}

function normalizeScores(scores: Record<string, number>) {
  const entries = Object.entries(scores);
  if (!entries.length) return {} as Record<string, number>;

  const maxScore = Math.max(...entries.map(([, score]) => score));
  const exponentials = entries.map(([action, score]) => [action, Math.exp(score - maxScore)] as const);
  const total = exponentials.reduce((sum, [, value]) => sum + value, 0);
  return exponentials.reduce<Record<string, number>>((acc, [action, value]) => {
    acc[action] = value / total;
    return acc;
  }, {});
}

function rankStrength(rank: string) {
  const index = TRICK_ORDER.indexOf(rank);
  return index === -1 ? 0 : (TRICK_ORDER.length - index) / TRICK_ORDER.length;
}

function cardControlScore(card: string, briscolaSuit: string) {
  const { suit, rank } = parseCard(card);
  return cardPoints(card) * 0.7 + rankStrength(rank) * 1.2 + (suit === briscolaSuit ? 0.9 : 0);
}

function handPotential(cards: string[], briscolaSuit: string) {
  return cards.reduce((sum, card) => sum + cardControlScore(card, briscolaSuit), 0);
}

function getTeam(match: LocalMatchSnapshot, playerId: string) {
  return match.room.teamByPlayer[playerId];
}

function teamUnits(match: LocalMatchSnapshot, team: Team) {
  return getTeamUnits(match, team);
}

function totalUnitBalance(match: LocalMatchSnapshot, playerId: string) {
  const team = getTeam(match, playerId);
  const myUnits = teamUnits(match, team);
  const oppUnits = teamUnits(match, team === "A" ? "B" : "A");
  return myUnits - oppUnits;
}

function chooseWeighted<T>(values: T[], weights: number[], rng: () => number) {
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  if (total <= 0) {
    return values[Math.floor(rng() * values.length)];
  }

  let threshold = rng() * total;
  for (let index = 0; index < values.length; index += 1) {
    threshold -= weights[index];
    if (threshold <= 0) {
      return values[index];
    }
  }
  return values[values.length - 1];
}

function currentWinningPlayer(table: TableEntry[], briscolaSuit: string) {
  return getWinningEntry(table, briscolaSuit)?.playerId ?? null;
}

function compareSameSuitCards(left: string, right: string) {
  const leftRank = TRICK_RANK.get(parseCard(left).rank) ?? 99;
  const rightRank = TRICK_RANK.get(parseCard(right).rank) ?? 99;
  return leftRank - rightRank;
}

function highestSuitCard(cards: string[], suit: string) {
  return [...cards]
    .filter((card) => parseCard(card).suit === suit)
    .sort(compareSameSuitCards)[0] ?? null;
}

function strongCardsInSuit(cards: string[], suit: string) {
  return cards.filter((card) => {
    const parsed = parseCard(card);
    return parsed.suit === suit && rankStrength(parsed.rank) >= 0.7;
  });
}

function isFigureRank(rank: string) {
  return rank === "K" || rank === "H" || rank === "F";
}

function countSuitCards(cards: string[], suit: string) {
  return cards.filter((card) => parseCard(card).suit === suit).length;
}

function getPlayersStillToAct(match: LocalMatchSnapshot, seatsToFill: number) {
  const players: string[] = [];
  let turnIndex = match.room.turnIndex;
  for (let offset = 0; offset < seatsToFill; offset += 1) {
    turnIndex = (turnIndex - 1 + match.room.playerOrder.length) % match.room.playerOrder.length;
    players.push(match.room.playerOrder[turnIndex]);
  }
  return players;
}

function hasHigherTrumpInHands(match: LocalMatchSnapshot, candidateCard: string, playerIds: string[]) {
  const candidateRank = TRICK_RANK.get(parseCard(candidateCard).rank) ?? 99;
  for (const playerId of playerIds) {
    const player = getPlayer(match, playerId);
    if (!player) continue;
    for (const card of player.hand) {
      const parsed = parseCard(card);
      if (parsed.suit !== parseCard(candidateCard).suit) continue;
      const rank = TRICK_RANK.get(parsed.rank) ?? 99;
      if (rank < candidateRank) {
        return true;
      }
    }
  }
  return false;
}

function getCurrentLeadSignal(match: LocalMatchSnapshot) {
  const leaderEntry = match.room.table[0];
  if (!leaderEntry?.callWord) return null;
  return {
    callerId: leaderEntry.playerId,
    partnerId: getPartnerId(match, leaderEntry.playerId),
    suit: parseCard(leaderEntry.card).suit,
    word: leaderEntry.callWord,
  };
}

function getLastCompletedTrickSignal(match: LocalMatchSnapshot) {
  const history = getCurrentHandHistory(match);
  const lastTrick = history[history.length - 1];
  if (!lastTrick) return null;

  const leadEntry = lastTrick.entries[0];
  const winningEntry = lastTrick.entries.find((entry) => entry.playerId === lastTrick.winnerId) ?? null;
  return {
    callerId: leadEntry.playerId,
    partnerId: getPartnerId(match, leadEntry.playerId),
    suit: parseCard(leadEntry.card).suit,
    word: leadEntry.callWord ?? null,
    winnerId: lastTrick.winnerId,
    winningCard: winningEntry?.card ?? null,
  };
}

class HeuristicActionScorer {
  constructor(private readonly settings: BotSettings) {}

  scoreActions(state: BecaccinoSearchState, actions: string[], playerId: string) {
    return actions.reduce<Record<string, number>>((acc, action) => {
      acc[action] = this.scoreAction(state, action, playerId);
      return acc;
    }, {});
  }

  private scoreAction(state: BecaccinoSearchState, action: string, playerId: string) {
    const match = state.snapshot;
    const room = match.room;
    const briscolaSuit = room.briscolaSuit ?? "CUPS";
    const player = getPlayer(match, playerId);
    if (!player) return 0;
    const publicVoids = getPublicVoidSuits(match);

    const { suit, rank } = parseCard(action);
    const pointValue = cardPoints(action);
    const control = rankStrength(rank);
    const handSize = player.hand.length;
    const leadSuit = room.table.length ? parseCard(room.table[0].card).suit : null;
    const tablePoints = room.table.reduce((sum, entry) => sum + cardPoints(entry.card), 0);
    const currentWinnerEntry = room.table.length ? getWinningEntry(room.table, briscolaSuit) : null;
    const currentWinnerId = room.table.length ? currentWinningPlayer(room.table, briscolaSuit) : null;
    const partnerId = getPartnerId(match, playerId);
    const partnerWinning = partnerId !== null && partnerId === currentWinnerId;
    const currentLeadSignal = getCurrentLeadSignal(match);
    const lastCompletedTrick = getLastCompletedTrickSignal(match);
    const actionEntry: TableEntry = { playerId, card: action };
    const tableAfterAction = [...room.table, actionEntry];
    const winnerAfterAction = getWinningEntry(tableAfterAction, briscolaSuit)?.playerId ?? null;
    const winsNow = winnerAfterAction === playerId;
    const isTrump = suit === briscolaSuit;
    const sameSuitCount = player.hand.filter((card) => parseCard(card).suit === suit).length;
    const strongestInSuit = highestSuitCard(player.hand, suit);
    const strongSuitCards = strongCardsInSuit(player.hand, suit).length;
    const myTeam = getTeam(match, playerId);
    const opponentsWinning =
      currentWinnerId !== null && getTeam(match, currentWinnerId) !== myTeam;
    const leadSuitCardsInHand = leadSuit ? countSuitCards(player.hand, leadSuit) : 0;
    const myTrumpCount = countSuitCards(player.hand, briscolaSuit);
    const playedTrumpCount =
      [...getCurrentHandHistory(match).flatMap((trick) => trick.entries), ...room.table].filter(
        (entry) => parseCard(entry.card).suit === briscolaSuit
      ).length;
    const knownNoOpponentTrump = playedTrumpCount + myTrumpCount >= 10;
    const chooserHasTrumpPlan =
      room.briscolaChooserId === playerId &&
      myTrumpCount >= 4 &&
      player.hand.some((card) => {
        const parsed = parseCard(card);
        return parsed.suit === briscolaSuit && (parsed.rank === "3" || parsed.rank === "2");
      });
    const seatsRemainingAfterPlay = room.playerOrder.length - tableAfterAction.length;
    const futurePlayers = getPlayersStillToAct(match, seatsRemainingAfterPlay);
    const isLastPlayer = seatsRemainingAfterPlay === 0;
    const nextPlayerId =
      !isLastPlayer
        ? room.playerOrder[(room.turnIndex - 1 + room.playerOrder.length) % room.playerOrder.length]
        : null;
    const isAce = rank === "1";
    const weakCardBonus = 1 - control;
    const leadSuitAce = leadSuit ? `${leadSuit}-1` : null;
    const hasLeadSuitAce = leadSuitAce ? player.hand.includes(leadSuitAce) : false;
    const partnerThreeSetup =
      !!currentWinnerEntry &&
      partnerWinning &&
      room.table.length === 2 &&
      parseCard(currentWinnerEntry.card).rank === "3" &&
      parseCard(currentWinnerEntry.card).suit === leadSuit;
    const recentOpponentBussoContinuation =
      !!leadSuit &&
      !!lastCompletedTrick &&
      lastCompletedTrick.word === "Busso" &&
      lastCompletedTrick.suit === leadSuit &&
      room.table.length > 0 &&
      getTeam(match, room.table[0].playerId) === getTeam(match, lastCompletedTrick.callerId) &&
      getTeam(match, room.table[0].playerId) !== myTeam;
    const lastPlayerKnownVoidInLeadSuit =
      !!leadSuit &&
      !!nextPlayerId &&
      !!publicVoids[nextPlayerId] &&
      publicVoids[nextPlayerId].has(leadSuit);
    const aceProtectedByThree =
      partnerThreeSetup &&
      leadSuit !== null &&
      suit === leadSuit &&
      leadSuit === briscolaSuit
        ? true
        : partnerThreeSetup && !lastPlayerKnownVoidInLeadSuit;
    const partnerGuaranteedTrumpWin =
      !!currentWinnerEntry &&
      partnerWinning &&
      parseCard(currentWinnerEntry.card).suit === briscolaSuit &&
      !hasHigherTrumpInHands(match, currentWinnerEntry.card, futurePlayers);
    let score = 0;

    if (!leadSuit) {
      score += sameSuitCount * 0.38;
      score += weakCardBonus * 0.35;
      score -= pointValue * 0.35;
      score -= isTrump ? 0.55 : 0;
      score += strongSuitCards >= 2 ? control * 0.95 : 0;
      if (handSize <= 3) {
        score += control * 0.55;
      }
      if (lastCompletedTrick?.winnerId === playerId && lastCompletedTrick.winningCard) {
        const winningSuit = parseCard(lastCompletedTrick.winningCard).suit;
        if (suit === winningSuit) {
          const isStrongReturn = strongestInSuit === action || control >= 0.7;
          if (isStrongReturn) {
            score += 0.2 + this.settings.winnerContinuationBonus * 0.25;
            score += strongSuitCards >= 2 ? 0.7 : 0;
            score += control * (0.45 + this.settings.winnerContinuationBonus * 0.45);
          } else {
            score -= 0.2 + this.settings.winnerContinuationBonus * 0.25;
          }
        }
      }
      if (chooserHasTrumpPlan && isTrump && room.trickCount <= 4 && !knownNoOpponentTrump) {
        score += control >= 0.7 ? 1.5 : 0.35;
      }
      if (chooserHasTrumpPlan && !isTrump && room.trickCount <= 3 && !knownNoOpponentTrump) {
        score -= 0.35;
      }
      if (knownNoOpponentTrump && isTrump && handSize > 3 && player.hand.some((card) => parseCard(card).suit !== briscolaSuit)) {
        score -= 1.8;
      }
      if (
        lastCompletedTrick?.partnerId === playerId &&
        lastCompletedTrick.winnerId === playerId &&
        lastCompletedTrick.word === "Busso" &&
        suit === lastCompletedTrick.suit
      ) {
        score += 1.6;
        score += control * 0.85;
      }
      if (
        lastCompletedTrick?.partnerId === playerId &&
        lastCompletedTrick.word === "Volo" &&
        suit === lastCompletedTrick.suit
      ) {
        score += 0.7;
        score += control * 0.65;
      }
      return score;
    }

    if (winsNow) {
      score += 1.4;
      score += tablePoints * 0.35;
      score += pointValue * 0.2;
      score -= control * 0.7;
      if (isAce && !isLastPlayer) {
        score -= this.settings.riskyAcePenalty;
      }
      if (isAce && isLastPlayer) {
        score += 0.55;
      }
      if (isTrump && leadSuit !== briscolaSuit) {
        score -= tablePoints <= 1 ? 0.7 : 0.2;
      }
      if (partnerWinning) {
        score -= tablePoints <= 1 ? 1.1 : 0.3;
      }
      if (
        currentLeadSignal &&
        currentLeadSignal.partnerId === playerId &&
        suit === currentLeadSignal.suit
      ) {
        if (currentLeadSignal.word === "Busso") {
          score += 1.8;
          score += strongestInSuit === action ? 1.25 : 0;
          score += control * 1.1;
        }
        if (currentLeadSignal.word === "Volo") {
          score += 1.4;
          score += strongestInSuit === action ? 0.95 : 0;
          score += control * 0.9;
        }
      }
      return score;
    }

    score += weakCardBonus * 0.8;
    score -= pointValue * (partnerWinning ? 0.15 : 0.9);
    score -= isTrump ? 0.7 : 0;
    if (partnerWinning) {
      score += 0.55;
      score += pointValue * 0.45;
      if (isFigureRank(rank)) {
        score += 1.1;
      }
      if (pointValue === 0) {
        score -= 0.35;
      }
      if (partnerGuaranteedTrumpWin) {
        score += pointValue * 1.35;
        if (isFigureRank(rank)) {
          score += 0.85;
        }
        if (isAce && !isTrump) {
          score += 1.7;
        }
      }
    }
    if (partnerThreeSetup && leadSuit && suit === leadSuit) {
      if (isAce) {
        score += aceProtectedByThree ? 3.6 : -2.1;
      } else if (hasLeadSuitAce) {
        score += aceProtectedByThree ? -2.4 : 0.25;
      }
    }
    if (
      leadSuit &&
      leadSuitCardsInHand === 0 &&
      isTrump &&
      winsNow &&
      (
        (currentLeadSignal &&
          currentLeadSignal.word === "Busso" &&
          getTeam(match, currentLeadSignal.callerId) !== myTeam) ||
        recentOpponentBussoContinuation
      )
    ) {
      score += 1.9 + tablePoints * 0.25;
    }
    if (opponentsWinning) {
      score -= pointValue * this.settings.losingPointPenalty;
      score -= control * 0.45;
      if (strongestInSuit === action) {
        score -= 0.45;
      }
      if (knownNoOpponentTrump && isTrump && winsNow && tablePoints > 0) {
        score += 1.6 + tablePoints * 0.35;
      }
    }
    if (isAce) {
      score -= opponentsWinning ? this.settings.riskyAcePenalty * 1.25 : this.settings.riskyAcePenalty * 0.8;
      if (!isLastPlayer) {
        score -= this.settings.riskyAcePenalty * 0.9;
      }
    }
    if (
      currentWinnerEntry &&
      partnerWinning &&
      isLastPlayer &&
      parseCard(currentWinnerEntry.card).rank === "3" &&
      parseCard(currentWinnerEntry.card).suit === leadSuit &&
      parseCard(action).suit === leadSuit
    ) {
      score += pointValue * 0.7;
      score += isAce ? 0.8 : 0;
    }
    if ((partnerWinning && isLastPlayer) || partnerGuaranteedTrumpWin) {
      if (isAce && !isTrump) {
        score += 3.2;
      }
    }
    if (
      currentLeadSignal &&
      currentLeadSignal.partnerId === playerId &&
      suit === currentLeadSignal.suit
    ) {
      if (currentLeadSignal.word === "Busso") {
        score += strongestInSuit === action ? 0.75 : -0.35;
        score += control * 0.5;
      }
      if (currentLeadSignal.word === "Volo") {
        score += strongestInSuit === action ? 0.95 : -0.45;
        score += control * 0.7;
      }
    }
    return score;
  }
}

class HeuristicPolicyModel {
  private readonly scorer: HeuristicActionScorer;

  constructor(settings: BotSettings) {
    this.scorer = new HeuristicActionScorer(settings);
  }

  getPriors(state: BecaccinoSearchState, actions: string[], playerId: string) {
    return normalizeScores(this.scorer.scoreActions(state, actions, playerId));
  }
}

class HeuristicRolloutPolicy {
  private readonly scorer: HeuristicActionScorer;

  constructor(settings: BotSettings) {
    this.scorer = new HeuristicActionScorer(settings);
  }

  select(state: BecaccinoSearchState, actions: string[], playerId: string) {
    if (Math.random() < 0.12) {
      return actions[Math.floor(Math.random() * actions.length)];
    }
    const scores = this.scorer.scoreActions(state, actions, playerId);
    return actions.reduce((bestAction, action) =>
      scores[action] > scores[bestAction] ? action : bestAction
    );
  }
}

class HeuristicValueModel {
  constructor(private readonly settings: BotSettings) {}

  evaluate(state: BecaccinoSearchState, playerId: string) {
    const match = state.snapshot;
    const team = getTeam(match, playerId);
    const opponentTeam = team === "A" ? "B" : "A";
    const briscolaSuit = match.room.briscolaSuit ?? "CUPS";
    const ownPotential = match.players
      .filter((player) => player.team === team)
      .reduce((sum, player) => sum + handPotential(player.hand, briscolaSuit), 0);
    const oppPotential = match.players
      .filter((player) => player.team === opponentTeam)
      .reduce((sum, player) => sum + handPotential(player.hand, briscolaSuit), 0);
    const unitBalance = totalUnitBalance(match, playerId) / TOTAL_HAND_UNITS;
    const potentialBalance = ((ownPotential - oppPotential) / 30) * (1 + this.settings.winnerContinuationBonus * 0.08);
    return Math.max(-1, Math.min(1, unitBalance + potentialBalance));
  }
}

class BecaccinoSearchState implements SearchableState<string> {
  constructor(public readonly snapshot: LocalMatchSnapshot) {}

  clone() {
    return new BecaccinoSearchState(cloneMatch(this.snapshot));
  }

  currentPlayer() {
    return getCurrentPlayerId(this.snapshot) ?? "";
  }

  legalActions() {
    return getLegalCards(this.snapshot, this.currentPlayer());
  }

  applyAction(action: string) {
    const currentPlayer = this.currentPlayer();
    const afterPlay = playCard(this.snapshot, currentPlayer, action);
    this.snapshot.players = afterPlay.players;
    this.snapshot.room = afterPlay.room;

    while (this.snapshot.room.phase === "trick_end") {
      const afterResolve = resolveTrick(this.snapshot);
      this.snapshot.players = afterResolve.players;
      this.snapshot.room = afterResolve.room;
    }
  }

  isTerminal() {
    return this.snapshot.room.phase === "hand_end" || this.snapshot.room.phase === "ended";
  }

  teamReward(playerId: string) {
    const team = getTeam(this.snapshot, playerId);
    const opponentTeam = team === "A" ? "B" : "A";
    const myUnits = teamUnits(this.snapshot, team);
    const opponentUnits = teamUnits(this.snapshot, opponentTeam);
    return (myUnits - opponentUnits) / TOTAL_HAND_UNITS;
  }

  observationKey(playerId: string) {
    const publicVoids = getPublicVoidSuits(this.snapshot);
    const visibleHistory = getCurrentHandHistory(this.snapshot).map((trick) =>
      trick.entries.map((entry) => `${entry.playerId}:${entry.card}:${entry.callWord ?? ""}`).join("|")
    );

    return JSON.stringify({
      phase: this.snapshot.room.phase,
      briscolaSuit: this.snapshot.room.briscolaSuit,
      turnPlayer: this.currentPlayer(),
      handNumber: this.snapshot.room.handNumber,
      trickCount: this.snapshot.room.trickCount,
      scoreA: this.snapshot.room.scoreTeamA,
      scoreB: this.snapshot.room.scoreTeamB,
      handA: this.snapshot.room.handTeamA,
      handB: this.snapshot.room.handTeamB,
      table: this.snapshot.room.table.map((entry) => `${entry.playerId}:${entry.card}:${entry.callWord ?? ""}`),
      history: visibleHistory,
      activeWord: this.snapshot.room.table[0]?.callWord ?? null,
      hands: this.snapshot.players.map((player) =>
        player.id === playerId
          ? { id: player.id, cards: sortCards(player.hand) }
          : { id: player.id, count: player.hand.length }
      ),
      voids: Object.fromEntries(
        Object.entries(publicVoids).map(([id, suits]) => [id, [...suits].sort()])
      ),
    });
  }

  redeterminizeToPlayerView(playerId: string, rng: () => number) {
    const base = cloneMatch(this.snapshot);
    const observer = getPlayer(base, playerId);
    if (!observer) {
      return new BecaccinoSearchState(base);
    }

    const publicCards = new Set<string>();
    for (const entry of base.room.table) {
      publicCards.add(entry.card);
    }
    for (const trick of getCurrentHandHistory(base)) {
      for (const entry of trick.entries) {
        publicCards.add(entry.card);
      }
    }

    const knownCards = new Set<string>([...observer.hand, ...publicCards]);
    const unknownCards = buildDeck().filter((card) => !knownCards.has(card));
    const voidSuits = getPublicVoidSuits(base);
    const remainingSlots = Object.fromEntries(
      base.players
        .filter((player) => player.id !== playerId)
        .map((player) => [player.id, player.hand.length])
    );

    for (const player of base.players) {
      if (player.id !== playerId) {
        player.hand = [];
      }
    }

    const opponentIds = Object.keys(remainingSlots);
    let success = false;
    for (let attempt = 0; attempt < 60 && !success; attempt += 1) {
      for (const opponentId of opponentIds) {
        const player = getPlayer(base, opponentId);
        if (player) {
          player.hand = [];
        }
      }

      const slots = { ...remainingSlots };
      const cards = shuffleInPlace([...unknownCards], rng);
      const orderedCards = cards.sort((left, right) => {
        const leftSuit = parseCard(left).suit;
        const rightSuit = parseCard(right).suit;
        const leftEligible = opponentIds.filter(
          (id) => slots[id] > 0 && !voidSuits[id].has(leftSuit)
        ).length;
        const rightEligible = opponentIds.filter(
          (id) => slots[id] > 0 && !voidSuits[id].has(rightSuit)
        ).length;
        return leftEligible - rightEligible || rng() - 0.5;
      });

      success = true;
      for (const card of orderedCards) {
        const suit = parseCard(card).suit;
        const eligible = opponentIds.filter((id) => slots[id] > 0 && !voidSuits[id].has(suit));
        const relaxedEligible = opponentIds.filter((id) => slots[id] > 0);
        const targetPool = eligible.length ? eligible : relaxedEligible;
        if (!targetPool.length) {
          success = false;
          break;
        }

        const targetId = chooseWeighted(
          targetPool,
          targetPool.map((id) => slots[id]),
          rng
        );
        const target = getPlayer(base, targetId);
        if (!target) {
          success = false;
          break;
        }
        target.hand.push(card);
        slots[targetId] -= 1;
      }
    }

    return new BecaccinoSearchState(base);
  }
}

function chooseBriscolaHeuristic(hand: string[], settings: BotSettings) {
  const suitScores = ["CUPS", "COINS", "CLUBS", "SWORDS"].reduce<
    Record<string, { value: number; count: number; cards: string[] }>
  >((acc, suit) => {
    acc[suit] = { value: 0, count: 0, cards: [] };
    return acc;
  }, {});

  const rankWeights: Record<string, number> = {
    "3": 3.6,
    "2": 3.0,
    "1": 3.4,
    K: 1.7,
    H: 1.4,
    F: 1.2,
    "7": 0.6,
    "6": 0.35,
    "5": 0.3,
    "4": 0.25,
  };

  for (const card of hand) {
    const { suit, rank } = parseCard(card);
    suitScores[suit].value += rankWeights[rank] ?? 0.2;
    suitScores[suit].count += 1;
    suitScores[suit].cards.push(card);
  }

  const controlPairs = [
    ["3", "2"],
    ["3", "1"],
    ["2", "1"],
  ];

  return (
    Object.entries(suitScores)
      .map(([suit, profile]) => {
        const ranks = new Set(profile.cards.map((card) => parseCard(card).rank));
        const pairBonus = controlPairs.reduce(
          (sum, [first, second]) => sum + (ranks.has(first) && ranks.has(second) ? 0.75 : 0),
          0
        );
        const lengthBonus = profile.count * settings.briscolaLengthWeight;
        const longSuitBonus = profile.count >= 4 ? 0.6 : profile.count >= 3 ? 0.3 : 0;
        return [suit, profile.value + lengthBonus + pairBonus + longSuitBonus] as const;
      })
      .sort((left, right) => right[1] - left[1])[0]?.[0] ?? "CUPS"
  );
}

function chooseBotCallWord(match: LocalMatchSnapshot, playerId: string, card: string) {
  if (match.room.table.length > 0) return null;

  const player = getPlayer(match, playerId);
  if (!player) return null;

  const { suit, rank } = parseCard(card);
  const remainingSuitCards = player.hand.filter((handCard) => handCard !== card && parseCard(handCard).suit === suit);
  const remainingStrongCards = strongCardsInSuit(remainingSuitCards, suit).length;
  const control = rankStrength(rank);

  if (!remainingSuitCards.length && control >= 0.7) {
    return "Volo";
  }

  if (remainingStrongCards >= 1 || (remainingSuitCards.length >= 2 && control >= 0.6)) {
    return "Busso";
  }

  return null;
}

function searchConfigFromSettings(settings: BotSettings): SearchConfig {
  return {
    iterations: settings.iterations,
    explorationC: settings.explorationC,
    maxDepth: settings.maxDepth,
    rolloutCount: settings.rolloutCount,
    blendRolloutAndValue: settings.blendRolloutAndValue,
  };
}

export function chooseBotAction(
  match: LocalMatchSnapshot,
  playerId: string,
  settings: BotSettings = DEFAULT_BOT_SETTINGS
): BotDecision {
  const room = match.room;
  const player = getPlayer(match, playerId);
  if (!player) {
    throw new Error("Bot non trovato.");
  }

  if (room.phase === "choose_briscola") {
    const briscola = chooseBriscolaHeuristic(player.hand, settings);
    return {
      kind: "choose_briscola",
      action: briscola,
      summary: `${player.name} sceglie ${briscola} come briscola.`,
      candidates: [],
      callWord: null,
    };
  }

  if (room.phase !== "playing") {
    throw new Error("Il bot puo' decidere solo durante la scelta della briscola o la fase di gioco.");
  }

  const searchState = new BecaccinoSearchState(cloneMatch(match));
  const searchConfig = searchConfigFromSettings(settings);
  const search = new PUCTSearch(
    searchConfig,
    new HeuristicPolicyModel(settings),
    new HeuristicRolloutPolicy(settings),
    new HeuristicValueModel(settings)
  );
  const result = search.search(searchState, playerId);
  const topChoices = result.debug.slice(0, 5);
  const callWord = chooseBotCallWord(match, playerId, result.bestAction);
  const summary = `${player.name} gioca ${result.bestAction}${callWord ? ` (${callWord})` : ""} dopo ${searchConfig.iterations} simulazioni.`;
  return {
    kind: "play_card",
    action: result.bestAction,
    summary,
    candidates: topChoices,
    callWord,
  };
}
