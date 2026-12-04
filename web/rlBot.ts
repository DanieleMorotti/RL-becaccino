// Bot driven by the policy network trained in rl/ (self-play PPO).
// The weights come from `rl/scripts/export_web.py` (rl/web/becaccino-rl.bin).
// The observation built here must stay identical to `VecEnv.observe` in rl/becaccino/venv.py;
// `rl/scripts/check_web_export.py` verifies that both sides pick the same cards.
import { LocalMatchSnapshot, TableEntry, getCurrentHandHistory, getPlayer } from "../../src/lib/becaccinoEngine";
import { parseCard } from "../../src/lib/gameLogic";
import type { BotDecision } from "../../src/lib/bot/becaccinoBot";

export const SUIT_KEYS = ["CUPS", "COINS", "CLUBS", "SWORDS"];
export const RANK_KEYS = ["4", "5", "6", "7", "F", "H", "K", "1", "2", "3"]; // ascending trick strength
const RANK_UNITS = [0, 0, 0, 0, 1, 1, 1, 3, 1, 1];
const CARD_F = 26;
const GLOBAL_F = 51;
const OBS_DIM = 40 * CARD_F + GLOBAL_F;
const TOTAL_UNITS = 35;

interface TensorInfo {
  name: string;
  shape: number[];
  offset: number;
  length: number;
}

function halfToFloat(h: number) {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

function erf(x: number) {
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sign * (1 - poly * Math.exp(-a * a));
}

function gelu(v: Float32Array) {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i += 1) {
    out[i] = 0.5 * v[i] * (1 + erf(v[i] * Math.SQRT1_2));
  }
  return out;
}

export class RlModel {
  private tensors = new Map<string, Float32Array>();
  private blocks: number;
  private width: number;

  constructor(buffer: ArrayBuffer) {
    const view = new DataView(buffer);
    const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
    if (magic !== "BRL1") {
      throw new Error("File del modello RL non valido.");
    }
    const headerLength = view.getUint32(4, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
    this.blocks = header.blocks;
    this.width = header.width;
    const dataStart = 8 + headerLength;
    for (const info of header.tensors as TensorInfo[]) {
      const values = new Float32Array(info.length);
      for (let i = 0; i < info.length; i += 1) {
        values[i] = halfToFloat(view.getUint16(dataStart + 2 * (info.offset + i), true));
      }
      this.tensors.set(info.name, values);
    }
  }

  private get(name: string) {
    const tensor = this.tensors.get(name);
    if (!tensor) throw new Error(`Tensore mancante nel modello RL: ${name}`);
    return tensor;
  }

  private linear(name: string, input: Float32Array) {
    const weight = this.get(`${name}.weight`);
    const bias = this.get(`${name}.bias`);
    const inDim = input.length;
    const out = new Float32Array(bias.length);
    for (let o = 0; o < out.length; o += 1) {
      let sum = bias[o];
      const row = o * inDim;
      for (let i = 0; i < inDim; i += 1) {
        sum += weight[row + i] * input[i];
      }
      out[o] = sum;
    }
    return out;
  }

  /** First layer: the observation is mostly zeros, so only the non-zero inputs are visited. */
  private sparseLinear(name: string, input: Float32Array) {
    const weight = this.get(`${name}.weight`);
    const bias = this.get(`${name}.bias`);
    const inDim = input.length;
    const active: number[] = [];
    for (let i = 0; i < inDim; i += 1) {
      if (input[i] !== 0) active.push(i);
    }
    const out = new Float32Array(bias.length);
    for (let o = 0; o < out.length; o += 1) {
      let sum = bias[o];
      const row = o * inDim;
      for (const i of active) {
        sum += weight[row + i] * input[i];
      }
      out[o] = sum;
    }
    return out;
  }

  private layerNorm(name: string, input: Float32Array) {
    const weight = this.get(`${name}.weight`);
    const bias = this.get(`${name}.bias`);
    const n = input.length;
    let mean = 0;
    for (let i = 0; i < n; i += 1) mean += input[i];
    mean /= n;
    let variance = 0;
    for (let i = 0; i < n; i += 1) variance += (input[i] - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / n + 1e-5);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      out[i] = (input[i] - mean) * scale * weight[i] + bias[i];
    }
    return out;
  }

  private trunk(obs: Float32Array) {
    let x = gelu(this.sparseLinear("trunk.inp", obs));
    for (let b = 0; b < this.blocks; b += 1) {
      const prefix = `trunk.blocks.${b}`;
      const hidden = gelu(this.linear(`${prefix}.fc1`, this.layerNorm(`${prefix}.norm`, x)));
      const delta = this.linear(`${prefix}.fc2`, hidden);
      for (let i = 0; i < this.width; i += 1) delta[i] += x[i];
      x = delta;
    }
    return gelu(this.layerNorm("trunk.norm", x));
  }

  cardLogits(obs: Float32Array) {
    return this.linear("card_head", this.trunk(obs));
  }

  trumpScore(obs: Float32Array) {
    return this.linear("trump_head", this.trunk(obs))[0];
  }
}

let modelPromise: Promise<RlModel> | null = null;

/** Downloads the weights once (about 4 MB) and keeps the model in memory. */
export function loadRlModel(url: string): Promise<RlModel> {
  if (!modelPromise) {
    modelPromise = fetch(url)
      .then((response) => {
        if (!response.ok) throw new Error(`Modello RL non trovato (${response.status}).`);
        return response.arrayBuffer();
      })
      .then((buffer) => new RlModel(buffer))
      .catch((error) => {
        modelPromise = null;
        throw error;
      });
  }
  return modelPromise;
}

/** Card id in the frame where the briscola is suit 0 (suit * 10 + rank strength). */
function canonicalId(card: string, trump: number) {
  const { suit, rank } = parseCard(card);
  return ((SUIT_KEYS.indexOf(suit) - trump + 4) % 4) * 10 + RANK_KEYS.indexOf(rank);
}

function cardFromCanonical(id: number, trump: number) {
  return `${SUIT_KEYS[(Math.floor(id / 10) + trump) % 4]}-${RANK_KEYS[id % 10]}`;
}

function beats(card: number, best: number) {
  const suit = Math.floor(card / 10);
  const bestSuit = Math.floor(best / 10);
  return (suit === bestSuit && card % 10 > best % 10) || (suit === 0 && bestSuit !== 0);
}

interface Encoded {
  obs: Float32Array;
  legal: number[];
}

/**
 * What `playerId` knows, as the network expects it. Seats are relative to the player
 * (0 = me, 1 = next to play, 2 = partner, 3 = previous); `trump` is the briscola suit index,
 * or the candidate suit while the briscola is being chosen (`trumpPhase`).
 */
function encodeObservation(match: LocalMatchSnapshot, playerId: string, trump: number, trumpPhase: boolean): Encoded {
  const room = match.room;
  const order = room.playerOrder;
  const me = order.indexOf(playerId);
  const rel = (id: string) => (me - order.indexOf(id) + 4) % 4; // the engine walks playerOrder backwards
  const player = getPlayer(match, playerId);
  if (!player) throw new Error("Bot non trovato.");

  const tricks = trumpPhase ? [] : getCurrentHandHistory(match);
  const table: TableEntry[] = trumpPhase ? [] : room.table;
  const t = tricks.length * 4 + table.length;

  const playedStep = new Int32Array(40).fill(-1);
  const playedRel = new Int32Array(40);
  const won = new Uint8Array(40);
  const voids = [0, 1, 2, 3].map(() => [false, false, false, false]);
  const readEntries = (entries: TableEntry[], firstStep: number) => {
    const leadSuit = entries.length ? Math.floor(canonicalId(entries[0].card, trump) / 10) : -1;
    entries.forEach((entry, index) => {
      const id = canonicalId(entry.card, trump);
      playedStep[id] = firstStep + index;
      playedRel[id] = rel(entry.playerId);
      if (index > 0 && Math.floor(id / 10) !== leadSuit) {
        voids[rel(entry.playerId)][leadSuit] = true;
      }
    });
  };
  tricks.forEach((trick, index) => {
    readEntries(trick.entries, index * 4);
    const winning = trick.entries.find((entry) => entry.playerId === trick.winnerId);
    if (winning) won[canonicalId(winning.card, trump)] = 1;
  });
  readEntries(table, tricks.length * 4);

  const inHand = new Uint8Array(40);
  for (const card of player.hand) inHand[canonicalId(card, trump)] = 1;

  const leadSuit = table.length ? Math.floor(canonicalId(table[0].card, trump) / 10) : -1;
  let bestCard = -1;
  let bestRel = -1;
  let tableUnits = 0;
  for (const entry of table) {
    const id = canonicalId(entry.card, trump);
    tableUnits += RANK_UNITS[id % 10];
    if (bestCard < 0 || beats(id, bestCard)) {
      bestCard = id;
      bestRel = rel(entry.playerId);
    }
  }

  let canFollow = false;
  for (let c = 0; c < 40; c += 1) {
    if (inHand[c] && Math.floor(c / 10) === leadSuit) canFollow = true;
  }
  const legal: number[] = [];
  const unseenPerSuit = [0, 0, 0, 0];
  const minePerSuit = [0, 0, 0, 0];
  const unseen = new Uint8Array(40);
  for (let c = 0; c < 40; c += 1) {
    const suit = Math.floor(c / 10);
    if (inHand[c]) {
      minePerSuit[suit] += 1;
      if (!canFollow || suit === leadSuit) legal.push(c);
    } else if (playedStep[c] < 0) {
      unseen[c] = 1;
      unseenPerSuit[suit] += 1;
    }
  }

  const obs = new Float32Array(OBS_DIM);
  const firstTableStep = 4 * Math.floor(t / 4);
  for (let suit = 0; suit < 4; suit += 1) {
    let higherUnseen = 0;
    for (let rank = 9; rank >= 0; rank -= 1) {
      const c = suit * 10 + rank;
      const base = c * CARD_F;
      const step = playedStep[c];
      obs[base] = inHand[c];
      obs[base + 1] = inHand[c] && (!canFollow || suit === leadSuit) ? 1 : 0;
      obs[base + 2] = unseen[c];
      if (step >= 0) {
        obs[base + 3 + playedRel[c]] = 1;
        obs[base + 7] = step >= firstTableStep ? 1 : 0;
        obs[base + 8 + Math.floor(step / 4)] = 1;
        obs[base + 18 + (step % 4)] = 1;
      }
      obs[base + 22] = won[c];
      obs[base + 23] = suit === leadSuit ? 1 : 0;
      obs[base + 24] = c === bestCard ? 1 : 0;
      obs[base + 25] = higherUnseen / 9;
      higherUnseen += unseen[c];
    }
  }

  const g = 40 * CARD_F;
  if (leadSuit >= 0) obs[g + leadSuit] = 1;
  obs[g + 4 + (t % 4)] = 1;
  obs[g + 8 + Math.min(Math.floor(t / 4), 9)] = 1;
  obs[g + 18 + rel(room.briscolaChooserId)] = 1;
  for (let seat = 1; seat < 4; seat += 1) {
    for (let suit = 0; suit < 4; suit += 1) {
      obs[g + 22 + (seat - 1) * 4 + suit] = voids[seat][suit] ? 1 : 0;
    }
  }
  const teamA = room.teamByPlayer[playerId] === "A";
  const myUnits = trumpPhase ? 0 : teamA ? room.handTeamA : room.handTeamB;
  const oppUnits = trumpPhase ? 0 : teamA ? room.handTeamB : room.handTeamA;
  obs[g + 34] = myUnits / TOTAL_UNITS;
  obs[g + 35] = oppUnits / TOTAL_UNITS;
  obs[g + 36] = tableUnits / 9;
  if (bestRel >= 0) obs[g + 37 + bestRel] = 1;
  for (let suit = 0; suit < 4; suit += 1) {
    obs[g + 41 + suit] = unseenPerSuit[suit] / 10;
    obs[g + 45 + suit] = minePerSuit[suit] / 10;
  }
  obs[g + 49] = bestRel === 2 ? 1 : 0;
  obs[g + 50] = trumpPhase ? 1 : 0;
  return { obs, legal };
}

export function chooseRlBotAction(model: RlModel, match: LocalMatchSnapshot, playerId: string): BotDecision {
  const room = match.room;
  const player = getPlayer(match, playerId);
  if (!player) {
    throw new Error("Bot non trovato.");
  }

  if (room.phase === "choose_briscola") {
    const scores = SUIT_KEYS.map((_, suit) => model.trumpScore(encodeObservation(match, playerId, suit, true).obs));
    const best = scores.indexOf(Math.max(...scores));
    return {
      kind: "choose_briscola",
      action: SUIT_KEYS[best],
      summary: `${player.name} sceglie ${SUIT_KEYS[best]} come briscola (rete RL).`,
      candidates: [],
      callWord: null,
    };
  }

  if (room.phase !== "playing" || !room.briscolaSuit) {
    throw new Error("Il bot puo' decidere solo durante la scelta della briscola o la fase di gioco.");
  }

  const trump = SUIT_KEYS.indexOf(room.briscolaSuit);
  const { obs, legal } = encodeObservation(match, playerId, trump, false);
  if (!legal.length) {
    throw new Error("Nessuna carta giocabile per il bot.");
  }
  const logits = model.cardLogits(obs);
  const top = Math.max(...legal.map((c) => logits[c]));
  const weights = legal.map((c) => Math.exp(logits[c] - top));
  const total = weights.reduce((sum, w) => sum + w, 0);
  const candidates = legal
    .map((c, index) => ({
      action: cardFromCanonical(c, trump),
      visits: 0,
      value: logits[c],
      prior: weights[index] / total,
    }))
    .sort((a, b) => b.value - a.value);
  return {
    kind: "play_card",
    action: candidates[0].action,
    summary: `${player.name} gioca ${candidates[0].action} (rete RL, ${(candidates[0].prior * 100).toFixed(0)}%).`,
    candidates: candidates.slice(0, 5),
    callWord: null,
  };
}
